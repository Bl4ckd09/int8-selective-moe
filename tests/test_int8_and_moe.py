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
        "bf16", "uniform_w8a8", "selective_w4_int8", "uniform_w4", "selective_w2_int8",
        "selective_w2_quant_router_shared", "uniform_w2",
    )]
    assert all(a > b for a, b in zip(descending, descending[1:]))


def test_report_cli(tmp_path):
    track_a = dict(m=16, n=4096, k=4096, method="triton_dyn_int8", latency_ms=0.125,
                   speedup=1.25, tflops=4.29, max_abs_err=0.012, rel_l2_err=0.009, cosine_sim=0.999937)
    track_b = dict(scheme="selective_w2_int8", perplexity=8.1, tokens_per_second=218.3,
                   peak_vram_gb=5.2, effective_bits=3.05, packed_weight_gb=2.9, bf16_weight_gb=10.5)
    for filename, row in [("int8_bench_example.json", track_a), ("moe_selective_example.json", track_b)]:
        (tmp_path / filename).write_text(json.dumps({"results": [row]}))
    result = subprocess.run([sys.executable, "-m", "int8_selective_moe.report", str(tmp_path)],
                            capture_output=True, text=True, check=True)
    assert "| 16 | 4096 | 4096 | triton_dyn_int8 | 0.125 |" in result.stdout
    assert "| selective_w2_int8 | 8.10 | 218.3 | 5.200 | 3.050 | 2.900 | 10.500 |" in result.stdout
