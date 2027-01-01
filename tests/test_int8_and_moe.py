import json
import math
import subprocess
import sys

import pytest
import torch
from torch import nn
from torch.nn.functional import cosine_similarity

from int8_selective_moe.int8_linear import (
    DynamicInt8Linear,
    int8_linear_ref,
    quantize_activations_per_row_ref,
    quantize_weights_int8,
)
from int8_selective_moe.selective_moe import (
    PRESETS,
    GroupwiseQuantLinear,
    apply_moe_quantization,
    classify_moe_module,
    dequantize_groupwise_asym,
    quantize_groupwise_asym,
)
from int8_selective_moe.triton_int8_kernel import (
    HAS_TRITON,
    quantize_activations_per_row_triton,
    triton_int8_matmul,
)
from int8_selective_moe.triton_grouped_moe import (
    GroupedBF16MoEBlock,
    GroupedQuantMoEBlock,
    build_moe_tile_map,
    moe_block_m,
)
from int8_selective_moe.triton_lowbit_kernel import HAS_TRITON as HAS_LOWBIT_TRITON
from int8_selective_moe.triton_lowbit_kernel import pack_int32_k, unpack_int32_k


@pytest.mark.parametrize("quantize", [quantize_weights_int8, quantize_activations_per_row_ref])
def test_int8_rows(quantize):
    x = torch.tensor([[0, 0, 0, 0], [2, -3, 0.1, 1], [0.25, 0, -0.125, 0.5]], dtype=torch.bfloat16)
    codes, scales = quantize(x)
    assert codes.shape == x.shape and codes.dtype == torch.int8
    assert scales.shape == x.shape[:1] and scales.dtype == torch.float32
    assert scales[0].item() == pytest.approx(1e-8)
    assert not codes[0].any()
    assert codes[1, 1] == -127 and codes[2, -1] == 127
    assert ((codes.float() * scales[:, None] - x.float()).abs() <= scales[:, None] / 2 + 1e-7).all()


@pytest.mark.skipif(not (HAS_TRITON and torch.cuda.is_available()), reason="requires CUDA and Triton")
@pytest.mark.parametrize("k", [4096, 4097, 14336])
def test_triton_quantizes_wide_strided_rows(k):
    x = torch.zeros((3, 2 * k), device="cuda", dtype=torch.bfloat16)[:, ::2]
    x[1:, ::3] = 1
    x[1, -1] = -4
    x[2, 0] = 8
    codes, scales = quantize_activations_per_row_triton(x)
    ref_codes, ref_scales = quantize_activations_per_row_ref(x)
    torch.testing.assert_close(codes, ref_codes, rtol=0, atol=0)
    torch.testing.assert_close(scales, ref_scales)


@pytest.mark.skipif(not (HAS_TRITON and torch.cuda.is_available()), reason="requires CUDA and Triton")
def test_triton_matmul_preserves_row_counts_across_buckets():
    rows = torch.arange(4097, device="cuda") % 7 - 3
    cols = torch.arange(29, device="cuda") % 5 - 2
    x = rows[:, None].expand(-1, 67).to(torch.int8).contiguous()
    w = cols[:, None].expand(-1, 67).to(torch.int8).contiguous()
    x_s = torch.full((4097,), 0.5, device="cuda")
    w_s = torch.full((29,), 0.25, device="cuda")
    expected = (rows[:, None] * cols * (67 / 8)).to(torch.bfloat16)
    for m in (1, 16, 17, 32, 4096, 4097):
        actual = triton_int8_matmul(x[:m], w, x_s[:m], w_s)
        torch.testing.assert_close(actual, expected[:m], rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(9, 67), (2, 5, 67)])
@pytest.mark.parametrize("bias", [True, False])
def test_dynamic_linear_accuracy(shape, bias):
    torch.manual_seed(35)
    linear = nn.Linear(67, 29, bias=bias).eval()
    converted = DynamicInt8Linear.from_linear(linear)
    x = torch.randn(*shape[:-1], 134)[..., ::2]
    ref, actual = linear(x), converted(x)
    assert actual.shape == (*shape[:-1], 29) and actual.dtype == x.dtype
    assert cosine_similarity(actual.flatten(), ref.flatten(), dim=0) > 0.999
    assert (actual - ref).norm() / ref.norm() < 0.02


def test_integer_reference_bfloat16_accumulation():
    x = torch.tensor([127, -127, 0], dtype=torch.bfloat16)
    w_q = torch.tensor([[127, -127, 5], [-127, -127, 1]], dtype=torch.int8)
    w_s = torch.tensor([0.25, 0.5])
    bias = torch.tensor([2, -4], dtype=x.dtype)
    actual = int8_linear_ref(x, w_q, w_s, bias)
    expect = torch.tensor([2 * 127**2 * 0.25 + 2, -4], dtype=torch.bfloat16)
    torch.testing.assert_close(actual, expect, rtol=0, atol=0)
    assert int8_linear_ref(x.reshape(1, 1, 3)[:, :0], w_q, w_s).shape == (1, 0, 2)


@pytest.mark.parametrize(("name", "role"), [
    ("model.layers.0.mlp.experts.0.gate_proj", "routed_expert"),
    ("model.layers.0.mlp.shared_expert.gate_proj", "shared_expert"),
    ("model.layers.0.mlp.shared_expert_gate", "router"),
    ("model.layers.0.mlp.gate", "router"),
    ("model.layers.0.self_attn.q_proj", "attention"),
    ("lm_head", "other"),
    ("model.layers.1.mlp.shared_experts.up_proj", "shared_expert"),
    ("model.layers.1.mlp.experts.7.down_proj", "routed_expert"),
    ("model.layers.3.block_sparse_moe.experts.0.w1", "routed_expert"),
    ("model.layers.3.block_sparse_moe.gate", "router"),
    ("model.layers.4.mlp.experts.3.up_proj", "routed_expert"),
    ("model.layers.4.mlp.router.classifier", "router"),
    ("model.layers.2.mlp.gate_proj", "other"),
    ("model.layers.0.mlp.experts.0.up_proj", "routed_expert"),
    ("model.layers.15.mlp.experts.63.down_proj", "routed_expert"),
    ("model.layers.15.mlp.gate", "router"),
    ("model.layers.15.self_attn.o_proj", "attention"),
])
def test_classify_moe_module(name, role):
    assert classify_moe_module(name) == role


@pytest.mark.parametrize(("bits", "atol"), [(2, 0.24), (3, 0.11), (4, 0.05)])
@pytest.mark.parametrize(("k", "group_size"), [(64, 64), (71, 64), (17, 5)])
def test_groupwise_roundtrip(bits, atol, k, group_size):
    generator = torch.Generator().manual_seed(4)
    weight = torch.rand(3, k, generator=generator) - 0.5
    weight[0] = -0.125
    state = quantize_groupwise_asym(weight, bits, group_size, mse_opt=False)
    groups = math.ceil(k / group_size)
    assert state["qweight"].dtype == torch.uint8
    assert state["qweight"].numel() == math.ceil(3 * groups * group_size * bits / 8)
    for name in ("scales", "zeros"):
        assert state[name].shape == (3, groups) and state[name].dtype == torch.float16
    actual = dequantize_groupwise_asym(state)
    assert actual.shape == weight.shape and actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.float(), weight, atol=atol, rtol=0)
    torch.testing.assert_close(actual[0].float(), weight[0], atol=0, rtol=0)


@pytest.mark.parametrize("bits", [2, 3])
def test_groupwise_clip_search_does_not_increase_mse(bits):
    generator = torch.Generator().manual_seed(50)
    weight = torch.randn(7, 129, generator=generator)
    weight[:, 0] = 9.0

    def mse(opt):
        state = quantize_groupwise_asym(weight, bits, mse_opt=opt)
        return (weight - dequantize_groupwise_asym(state, torch.float32)).square().mean()

    assert mse(True) < mse(False)


@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("k", [64, 71])
def test_int32_k_pack_roundtrip(bits, k):
    pack = 32 // bits
    k_pad = math.ceil(k / 64) * 64
    generator = torch.Generator().manual_seed(42)
    codes = torch.randint(1 << bits, (5, k_pad), generator=generator, dtype=torch.uint8)
    codes[0, :pack] = (1 << bits) - 1
    packed = pack_int32_k(codes, bits)
    assert packed.shape == (k_pad // pack, 5) and packed.is_contiguous()
    assert packed.dtype == torch.int32 and packed[0, 0].item() == -1
    word = sum(code << (bits * lane) for lane, code in enumerate(codes[1, pack:2 * pack].tolist()))
    assert packed[1, 1].item() & 0xFFFF_FFFF == word
    torch.testing.assert_close(unpack_int32_k(packed, k_pad, bits), codes)
    torch.testing.assert_close(unpack_int32_k(packed, k, bits), codes[:, :k])


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize(("k", "group_size", "dtype"), [(71, 64, torch.bfloat16), (17, 5, torch.float32)])
def test_groupwise_linear_cpu(bits, k, group_size, dtype):
    generator = torch.Generator().manual_seed(43)
    w = torch.randn(11, k, generator=generator, dtype=dtype)
    x = torch.randn(2, 3, 2 * k, generator=generator, dtype=dtype)[..., ::2]
    bias = torch.randn(11, generator=generator, dtype=dtype)
    state = quantize_groupwise_asym(w, bits, group_size)
    layer = GroupwiseQuantLinear(state, bias)
    ref = nn.functional.linear(x, dequantize_groupwise_asym(state, dtype), bias)
    torch.testing.assert_close(layer(x), ref, atol=0, rtol=0)
    k_pad = math.ceil(k / group_size) * group_size
    packed_bytes = math.ceil(11 * k_pad * bits / 8)
    if bits != 3:
        pack = 32 // bits
        assert layer.qweight.shape == (math.ceil(k_pad / pack), 11)
        assert layer.qweight.dtype == torch.int32 and layer.qweight.is_contiguous()
        assert layer.scales.shape == (k_pad // group_size, 11)
        assert layer.scales.is_contiguous() and layer.zeros.is_contiguous()
        packed_bytes = math.ceil(k_pad / pack) * 11 * 4
    assert layer.weight_bytes() == packed_bytes + 4 * 11 * (k_pad // group_size)


@pytest.mark.skipif(not (HAS_LOWBIT_TRITON and torch.cuda.is_available()), reason="requires CUDA and Triton")
@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize(("k", "group_size", "has_bias"), [(71, 64, True), (135, 24, False)])
def test_triton_groupwise_linear_parity(bits, k, group_size, has_bias, monkeypatch):
    device, dtype = "cuda", torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(44)
    w = torch.randn(137, k, generator=generator, device=device, dtype=dtype) / math.sqrt(k)
    x = torch.randn(3, 5, 2 * k, generator=generator, device=device, dtype=dtype)[..., ::2]
    bias = torch.randn(137, generator=generator, device=device, dtype=dtype) if has_bias else None
    state = quantize_groupwise_asym(w, bits, group_size)
    layer = GroupwiseQuantLinear(state, bias)
    ref_weight = dequantize_groupwise_asym(state)

    def unexpected_dequant(*args):
        pytest.fail("CUDA BF16 forward materialized the full dequantized weight")

    monkeypatch.setattr("int8_selective_moe.selective_moe._dequantize_groupwise_codes", unexpected_dequant)
    for inputs in (x[0, 0], x, x[:0]):
        ref = nn.functional.linear(inputs, ref_weight, bias)
        torch.testing.assert_close(layer(inputs), ref, atol=0.004, rtol=0.016)


class TinyMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Linear(64, 64)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(64, 4)
        self.mlp.shared_expert = nn.Linear(64, 64)
        self.mlp.experts = nn.ModuleList(nn.Sequential(nn.Linear(64, 128), nn.Linear(128, 64)) for _ in range(4))
        self.lm_head = nn.Linear(64, 16)

    def forward(self, x):
        x = self.self_attn(x)
        routed = torch.stack([expert(x) for expert in self.mlp.experts], dim=-1)
        y = (routed * self.mlp.gate(x).softmax(-1).unsqueeze(-2)).sum(-1)
        return self.lm_head(y + self.mlp.shared_expert(x))


def test_quantize_all_presets():
    expected = {
        "bf16": ("bf16", "bf16", "bf16", "bf16"),
        "uniform_w8a8": ("int8", "int8", "int8", "int8"),
        "uniform_w4": ("w4", "w4", "w4", "w4"),
        "uniform_w2": ("w2", "w2", "w2", "w2"),
        "selective_w4_int8": ("w4", "int8", "bf16", "int8"),
        "selective_w2_int8": ("w2", "int8", "bf16", "int8"),
        "selective_w4_bf16": ("w4", "bf16", "bf16", "bf16"),
        "selective_w2_bf16": ("w2", "bf16", "bf16", "bf16"),
        "selective_w2_quant_router_shared": ("w2", "w2", "w2", "int8"),
    }
    assert set(PRESETS) == set(expected)
    generator = torch.Generator().manual_seed(21)
    x = torch.randn(3, 64, generator=generator).bfloat16()
    effective = {}
    for name, formats in expected.items():
        model = TinyMoE().bfloat16().eval()
        head = model.lm_head
        weights = sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Linear) and m is not head)
        stats = apply_moe_quantization(model, name)
        assert stats["counts_by_role"] == {
            "routed_expert": 8, "shared_expert": 1, "router": 1, "attention": 1, "other": 1,
        }
        assert stats["replaced_by_role"] == {
            role: count if fmt != "bf16" else 0
            for role, count, fmt in zip(stats["counts_by_role"], (8, 1, 1, 1, 1), (*formats, "bf16"))
        }
        assert model.lm_head is head and head.weight.dtype == torch.bfloat16
        packed = 0
        for group, fmt in zip((
            [linear for expert in model.mlp.experts for linear in expert],
            [model.mlp.shared_expert], [model.mlp.gate], [model.self_attn],
        ), formats):
            for layer in group:
                if fmt == "bf16":
                    assert isinstance(layer, nn.Linear) and layer.weight.dtype == torch.bfloat16
                    packed += layer.weight.numel() * 2
                elif fmt == "int8":
                    assert isinstance(layer, DynamicInt8Linear)
                    packed += layer.out_features * (layer.in_features + 4)
                else:
                    assert isinstance(layer, GroupwiseQuantLinear) and layer.bits == int(fmt[1:])
                    groups = layer.out_features * math.ceil(layer.in_features / layer.group_size)
                    size = math.ceil(groups * layer.group_size * layer.bits / 8) + 4 * groups
                    assert layer.weight_bytes() == size
                    packed += size
        assert stats["packed_weight_gb"] == packed / 1e9
        assert stats["bf16_weight_gb"] == 2 * weights / 1e9
        assert stats["effective_bits"] == 8 * packed / weights
        effective[name] = stats["effective_bits"]
        with torch.inference_mode():
            y = model(x)
        assert y.shape == (3, 16) and y.dtype == torch.bfloat16 and y.isfinite().all()

    # Uniform W4 cannot be larger than selective W4: it also compresses the
    # attention, shared expert and router that selective W4 leaves wider.
    descending = [effective[name] for name in (
        "bf16", "uniform_w8a8", "selective_w4_bf16", "selective_w4_int8", "uniform_w4",
        "selective_w2_bf16", "selective_w2_int8", "selective_w2_quant_router_shared", "uniform_w2",
    )]
    assert all(a > b for a, b in zip(descending, descending[1:]))


def test_report_cli(tmp_path):
    track_a = dict(m=16, n=4096, k=4096, method="triton_dyn_int8", latency_ms=0.125,
                   speedup=1.25, tflops=4.29, max_abs_err=0.012, rel_l2_err=0.009, cosine_sim=0.999937)
    track_b = dict(scheme="selective_w2_int8", perplexity=8.1, tokens_per_second=218.3,
                   peak_vram_gb=5.2, effective_bits=3.05, packed_weight_gb=2.9, bf16_weight_gb=10.5)
    track_c = dict(m=1, n=1408, k=2048, bits=2, method="triton_fused_w2", latency_ms=0.05,
                   speedup_vs_bf16=1.5, speedup_vs_pytorch_dequant=3.0, max_abs_err=0, effective_gb_s=22.5)
    for filename, row in [
        ("int8_bench_example.json", track_a), ("moe_selective_example.json", track_b),
        ("lowbit_bench_example.json", track_c),
    ]:
        (tmp_path / filename).write_text(json.dumps({"results": [row]}))
    result = subprocess.run([sys.executable, "-m", "int8_selective_moe.report", str(tmp_path)],
                            capture_output=True, text=True, check=True)
    assert "| 16 | 4096 | 4096 | triton_dyn_int8 | 0.125 |" in result.stdout
    assert "| selective_w2_int8 | 8.10 | 218.3 | 5.200 | 3.050 | 2.900 | 10.500 |" in result.stdout
    assert "Track C — Fused W4A16/W2A16" in result.stdout
    assert "| 1 | 1408 | 2048 | 2 | triton_fused_w2 | 0.050 | 1.500 | 3.000 | 0.00000 | 22.50 |" in result.stdout


def test_report_decode_cli(tmp_path):
    row = dict(arm="selective_w4_int8", batch=8, prefill_tok_per_sec=12000.4,
               decode_tok_per_sec=210.25, ms_per_step=38.05, peak_vram_gb=10.318)
    (tmp_path / "moe_decode_example.json").write_text(json.dumps({"results": [row]}))
    result = subprocess.run([sys.executable, "-m", "int8_selective_moe.report", str(tmp_path)],
                            capture_output=True, text=True, check=True)
    assert "Track D — KV-cache decode" in result.stdout
    assert "| selective_w4_int8 | 8 | 12000.4 | 210.2 | 38.050 | 10.318 |" in result.stdout


def _assert_tile_map(flat_ids, num_experts, block_m):
    tile_expert_ids, tile_token_ids, num_tiles = build_moe_tile_map(flat_ids, num_experts, block_m)
    m_total = flat_ids.numel()
    max_tiles = (m_total + block_m - 1) // block_m + num_experts
    assert tile_expert_ids.shape == (max_tiles,) and tile_expert_ids.dtype == torch.int32
    assert tile_token_ids.shape == (max_tiles * block_m,) and tile_token_ids.dtype == torch.int32
    assert num_tiles.shape == (1,) and num_tiles.dtype == torch.int32
    active = int(num_tiles.item())
    tokens = tile_token_ids[: active * block_m].view(active, block_m)
    experts = tile_expert_ids[:active]
    covered = tokens[tokens >= 0]
    assert covered.numel() == m_total
    assert covered.unique().numel() == m_total
    assert set(covered.tolist()) == set(range(m_total))
    for tile in range(active):
        live = tokens[tile][tokens[tile] >= 0]
        assert live.numel() > 0
        assert (flat_ids[live.long()] == experts[tile]).all()
        if tile and experts[tile] == experts[tile - 1]:
            assert (tokens[tile - 1] >= 0).sum() == block_m
    if active < max_tiles:
        assert (tile_token_ids[active * block_m :] == -1).all()
    counts = torch.bincount(flat_ids, minlength=num_experts)
    expect_tiles = int(((counts + block_m - 1) // block_m).sum())
    assert active == expect_tiles


@pytest.mark.parametrize(("m_total", "num_experts", "seed"), [(4, 8, 1), (128, 8, 2), (7, 6, 3)])
def test_build_moe_tile_map_coverage(m_total, num_experts, seed):
    generator = torch.Generator().manual_seed(seed)
    flat_ids = torch.randint(num_experts, (m_total,), generator=generator)
    if m_total >= 4:
        flat_ids[0] = 0
        flat_ids[1] = num_experts - 1
    block_m = moe_block_m(m_total)
    _assert_tile_map(flat_ids, num_experts, block_m)
    _assert_tile_map(flat_ids, num_experts, 16)


@pytest.mark.parametrize("block_m", [16, 32])
def test_build_moe_tile_map_no_assignments(block_m):
    flat_ids = torch.empty(0, dtype=torch.int64)
    _assert_tile_map(flat_ids, 8, block_m)
    experts, tokens, count = build_moe_tile_map(flat_ids, 8, block_m)
    assert experts.device == tokens.device == count.device == flat_ids.device
    assert (experts == 0).all()


def test_build_moe_tile_map_empty_experts():
    flat_ids = torch.tensor([1, 1, 5, 5, 5, 1, 5], dtype=torch.int64)
    _assert_tile_map(flat_ids, 8, 4)
    tile_expert_ids, _, num_tiles = build_moe_tile_map(flat_ids, 8, 4)
    used = set(tile_expert_ids[: int(num_tiles.item())].tolist())
    assert used == {1, 5}


class _QwenExpert(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _QwenSparseMoe(nn.Module):
    def __init__(self, hidden=64, intermediate=32, shared=48, experts=4, top_k=2):
        super().__init__()
        self.gate = nn.Linear(hidden, experts, bias=False)
        self.experts = nn.ModuleList(_QwenExpert(hidden, intermediate) for _ in range(experts))
        self.shared_expert = _QwenExpert(hidden, shared)
        self.shared_expert_gate = nn.Linear(hidden, 1, bias=False)
        self.top_k = top_k
        self.norm_topk_prob = True
        self.num_experts = experts

    def forward(self, hidden_states):
        batch, seq, dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, dim)
        router_logits = self.gate(hidden_states)
        routing_weights = nn.functional.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected = torch.topk(routing_weights, self.top_k, dim=-1)
        if self.norm_topk_prob:
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(hidden_states.dtype)
        final = hidden_states.new_zeros(hidden_states.shape)
        expert_mask = nn.functional.one_hot(selected, num_classes=self.num_experts).permute(2, 1, 0)
        for expert_idx in range(self.num_experts):
            idx, top_x = torch.where(expert_mask[expert_idx])
            current = self.experts[expert_idx](hidden_states[top_x]) * routing_weights[top_x, idx, None]
            final.index_add_(0, top_x, current.to(hidden_states.dtype))
        shared = nn.functional.sigmoid(self.shared_expert_gate(hidden_states)) * self.shared_expert(hidden_states)
        return (final + shared).reshape(batch, seq, dim), router_logits


def _quantize_experts_sequential(block, bits, group_size=64):
    for expert in block.experts:
        expert.gate_proj = GroupwiseQuantLinear.from_linear(expert.gate_proj, bits, group_size)
        expert.up_proj = GroupwiseQuantLinear.from_linear(expert.up_proj, bits, group_size)
        expert.down_proj = GroupwiseQuantLinear.from_linear(expert.down_proj, bits, group_size)
    return block


@pytest.mark.parametrize("bits", [2, 4])
def test_grouped_quant_moe_block_cpu_parity(bits):
    torch.manual_seed(7)
    block = _QwenSparseMoe().bfloat16().eval()
    grouped = GroupedQuantMoEBlock.from_qwen2_moe_block(block, bits).eval()
    sequential = _quantize_experts_sequential(block, bits).eval()
    x = torch.randn(2, 3, 64).bfloat16()
    with torch.inference_mode():
        ref, ref_logits = sequential(x)
        actual, logits = grouped(x)
    torch.testing.assert_close(logits, ref_logits, atol=0, rtol=0)
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)
    packed = 0
    for expert in sequential.experts:
        packed += expert.gate_proj.weight_bytes() + expert.up_proj.weight_bytes() + expert.down_proj.weight_bytes()
    assert grouped.weight_bytes() == packed
    assert grouped.gate is sequential.gate
    assert grouped.shared_expert is sequential.shared_expert
    assert grouped.shared_expert_gate is sequential.shared_expert_gate


@pytest.mark.skipif(not (HAS_LOWBIT_TRITON and torch.cuda.is_available()), reason="requires CUDA and Triton")
@pytest.mark.parametrize("bits", [2, 4])
def test_grouped_quant_moe_block_cuda_parity(bits):
    torch.manual_seed(8)
    block = _QwenSparseMoe().bfloat16().cuda().eval()
    grouped = GroupedQuantMoEBlock.from_qwen2_moe_block(block, bits).eval()
    sequential = _quantize_experts_sequential(block, bits).eval()
    x = torch.randn(2, 8, 64, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        ref, _ = sequential(x)
        actual, _ = grouped(x)
    torch.testing.assert_close(actual, ref, atol=0.02, rtol=0.02)


class _GroupedTinyMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Linear(64, 64)
        self.mlp = _QwenSparseMoe()
        self.lm_head = nn.Linear(64, 16)

    def forward(self, x):
        hidden, _ = self.mlp(self.self_attn(x).unsqueeze(0))
        return self.lm_head(hidden.squeeze(0))


@pytest.mark.parametrize("scheme", ["selective_w4_int8", "selective_w2_int8"])
def test_apply_moe_quantization_grouped(scheme):
    torch.manual_seed(9)
    model = _GroupedTinyMoE().bfloat16().eval()
    bits = 4 if scheme == "selective_w4_int8" else 2
    stats = apply_moe_quantization(model, scheme, grouped_moe=True)
    assert isinstance(model.mlp, GroupedQuantMoEBlock) and model.mlp.bits == bits
    assert isinstance(model.mlp.shared_expert.gate_proj, DynamicInt8Linear)
    assert isinstance(model.mlp.gate, nn.Linear) and model.mlp.gate.weight.dtype == torch.bfloat16
    assert isinstance(model.mlp.shared_expert_gate, nn.Linear)
    assert isinstance(model.self_attn, DynamicInt8Linear)
    assert stats["counts_by_role"] == {
        "routed_expert": 12, "shared_expert": 3, "router": 2, "attention": 1, "other": 1,
    }
    assert stats["replaced_by_role"] == {
        "routed_expert": 12, "shared_expert": 3, "router": 0, "attention": 1, "other": 0,
    }
    packed = model.mlp.weight_bytes()
    for layer in (
        model.mlp.shared_expert.gate_proj, model.mlp.shared_expert.up_proj,
        model.mlp.shared_expert.down_proj, model.self_attn,
    ):
        packed += layer.out_features * (layer.in_features + 4)
    packed += 2 * (model.mlp.gate.weight.numel() + model.mlp.shared_expert_gate.weight.numel())
    weights = (
        12 * 64 * 32 + 3 * 64 * 48 + model.mlp.gate.weight.numel()
        + model.mlp.shared_expert_gate.weight.numel() + model.self_attn.in_features * model.self_attn.out_features
    )
    assert stats["packed_weight_gb"] == packed / 1e9
    assert stats["bf16_weight_gb"] == 2 * weights / 1e9
    assert stats["effective_bits"] == 8 * packed / weights
    x = torch.randn(3, 64).bfloat16()
    with torch.inference_mode():
        y = model(x)
    assert y.shape == (3, 16) and y.dtype == torch.bfloat16 and y.isfinite().all()


def test_grouped_bf16_moe_block_cpu_parity():
    torch.manual_seed(11)
    block = _QwenSparseMoe().bfloat16().eval()
    grouped = GroupedBF16MoEBlock.from_qwen2_moe_block(block).eval()
    x = torch.randn(2, 3, 64).bfloat16()
    with torch.inference_mode():
        ref, ref_logits = block(x)
        actual, logits = grouped(x)
    torch.testing.assert_close(logits, ref_logits, atol=0, rtol=0)
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)
    packed = 0
    for expert in block.experts:
        packed += 2 * (
            expert.gate_proj.weight.numel() + expert.up_proj.weight.numel() + expert.down_proj.weight.numel()
        )
    assert grouped.weight_bytes() == packed
    assert grouped.gate is block.gate
    assert grouped.shared_expert is block.shared_expert
    assert grouped.shared_expert_gate is block.shared_expert_gate
    assert grouped.gate_up_w.shape == (4, 64, 64) and grouped.down_w.shape == (4, 32, 64)


class _OlmoeSparseMoe(nn.Module):
    def __init__(self, hidden=64, intermediate=32, experts=4, top_k=2):
        super().__init__()
        self.gate = nn.Linear(hidden, experts, bias=False)
        self.experts = nn.ModuleList(_QwenExpert(hidden, intermediate) for _ in range(experts))
        self.top_k = top_k
        self.norm_topk_prob = False
        self.num_experts = experts

    def forward(self, hidden_states):
        batch, seq, dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, dim)
        router_logits = self.gate(hidden_states)
        routing_weights = nn.functional.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected = torch.topk(routing_weights, self.top_k, dim=-1)
        routing_weights = routing_weights.to(hidden_states.dtype)
        final = hidden_states.new_zeros(hidden_states.shape)
        expert_mask = nn.functional.one_hot(selected, num_classes=self.num_experts).permute(2, 1, 0)
        for expert_idx in range(self.num_experts):
            idx, top_x = torch.where(expert_mask[expert_idx])
            current = self.experts[expert_idx](hidden_states[top_x]) * routing_weights[top_x, idx, None]
            final.index_add_(0, top_x, current.to(hidden_states.dtype))
        return final.reshape(batch, seq, dim), router_logits


@pytest.mark.parametrize("bits", [2, 4])
def test_grouped_quant_moe_block_olmoe_no_shared(bits):
    torch.manual_seed(14)
    block = _OlmoeSparseMoe().bfloat16().eval()
    grouped = GroupedQuantMoEBlock.from_qwen2_moe_block(block, bits).eval()
    sequential = _quantize_experts_sequential(block, bits).eval()
    x = torch.randn(2, 3, 64).bfloat16()
    with torch.inference_mode():
        ref, ref_logits = sequential(x)
        actual, logits = grouped(x)
    torch.testing.assert_close(logits, ref_logits, atol=0, rtol=0)
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)
    assert grouped.shared_expert is None and grouped.shared_expert_gate is None
    assert not hasattr(block, "shared_expert")


def test_apply_moe_quantization_olmoe_grouped():
    torch.manual_seed(15)
    model = nn.Module()
    model.self_attn = nn.Linear(64, 64)
    model.mlp = _OlmoeSparseMoe()
    model.lm_head = nn.Linear(64, 16)
    model = model.bfloat16().eval()
    stats = apply_moe_quantization(model, "selective_w4_bf16", grouped_moe=True)
    assert isinstance(model.mlp, GroupedQuantMoEBlock) and model.mlp.bits == 4
    assert model.mlp.shared_expert is None
    assert isinstance(model.mlp.gate, nn.Linear) and model.mlp.gate.weight.dtype == torch.bfloat16
    assert isinstance(model.self_attn, nn.Linear) and model.self_attn.weight.dtype == torch.bfloat16
    assert stats["counts_by_role"]["shared_expert"] == 0
    assert stats["replaced_by_role"]["routed_expert"] == 12
    x = torch.randn(2, 3, 64).bfloat16()
    with torch.inference_mode():
        hidden, _ = model.mlp(model.self_attn(x))
    assert hidden.shape == x.shape and hidden.isfinite().all()


@pytest.mark.skipif(not (HAS_LOWBIT_TRITON and torch.cuda.is_available()), reason="requires CUDA and Triton")
def test_grouped_bf16_moe_block_cuda_parity():
    torch.manual_seed(12)
    block = _QwenSparseMoe().bfloat16().cuda().eval()
    grouped = GroupedBF16MoEBlock.from_qwen2_moe_block(block).eval()
    x = torch.randn(2, 8, 64, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        ref, _ = block(x)
        actual, _ = grouped(x)
    torch.testing.assert_close(actual, ref, atol=0.02, rtol=0.02)


def test_apply_moe_quantization_grouped_bf16():
    torch.manual_seed(13)
    model = _GroupedTinyMoE().bfloat16().eval()
    stats = apply_moe_quantization(model, "bf16", grouped_moe=True)
    assert isinstance(model.mlp, GroupedBF16MoEBlock)
    assert isinstance(model.mlp.gate, nn.Linear) and model.mlp.gate.weight.dtype == torch.bfloat16
    assert isinstance(model.self_attn, nn.Linear)
    assert stats["effective_bits"] == 16.0
    assert stats["replaced_by_role"]["routed_expert"] == 0
    x = torch.randn(3, 64).bfloat16()
    with torch.inference_mode():
        y = model(x)
    assert y.shape == (3, 16) and y.dtype == torch.bfloat16 and y.isfinite().all()


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not (HAS_TRITON and torch.cuda.is_available()), reason="requires CUDA and Triton")),
])
def test_dynamic_int8_preserves_fp16_precision(device):
    # 1 + 2^-10 is representable in FP16 but rounds to 1 in BF16.
    x = torch.ones((2, 3, 2), device=device, dtype=torch.float16)[..., ::2]
    weight = torch.ones((1, 1), device=device, dtype=torch.int8)
    scale = torch.ones(1, device=device, dtype=torch.float32)
    bias = torch.tensor([2**-10], device=device, dtype=x.dtype)
    layer = DynamicInt8Linear(weight, scale, bias)
    for actual in (int8_linear_ref(x, weight, scale, bias), layer(x)):
        torch.testing.assert_close(actual, torch.full_like(x, 1 + 2**-10), rtol=0, atol=0)
    assert layer(x[:0]).dtype == torch.float16


@pytest.mark.parametrize("scheme,expected", [
    ("uniform_w8a8", "sequential"), ("bf16", "grouped"), ("selective_w2_int8", "grouped"),
])
def test_observe_expert_path(scheme, expected):
    from int8_selective_moe.selective_moe import observe_expert_path

    model = _GroupedTinyMoE().bfloat16().eval()
    apply_moe_quantization(model, scheme, grouped_moe=True)
    path, _ = observe_expert_path(model, lambda: model(torch.ones(2, 64, dtype=torch.bfloat16)))
    assert path == expected
    with pytest.raises(ValueError, match="Missing or mixed"):
        observe_expert_path(model, lambda: None)
    assert not model.mlp._forward_pre_hooks


def test_decode_checks_warmup_path_before_timing():
    from types import SimpleNamespace
    from int8_selective_moe.bench_decode import _measure

    class Switch(nn.Module):
        def __init__(self):
            super().__init__()
            self.prefill = _GroupedTinyMoE().bfloat16()
            apply_moe_quantization(self.prefill, "bf16", grouped_moe=True)
            self.decode = _GroupedTinyMoE().bfloat16()

        def forward(self, input_ids, use_cache, past_key_values=None):
            block = self.prefill if past_key_values is None else self.decode
            logits = block(torch.ones(2, 64, dtype=torch.bfloat16))
            return SimpleNamespace(logits=logits.unsqueeze(0), past_key_values=True)

    with pytest.raises(ValueError, match="changed between prefill and decode"):
        _measure(Switch(), torch.ones(1, 2, dtype=torch.long), 4)
