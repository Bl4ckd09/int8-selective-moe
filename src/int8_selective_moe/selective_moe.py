"""Packed weight-only quantization and MoE role-based replacement."""

import torch
from torch import nn
from torch.nn import functional as F

from .int8_linear import DynamicInt8Linear
from .triton_lowbit_kernel import HAS_TRITON, pack_int32_k, triton_groupwise_linear, unpack_int32_k


ROLES = ("routed_expert", "shared_expert", "router", "attention", "other")


def classify_moe_module(name: str) -> str:
    parts = set(name.lower().split("."))
    if parts & {"shared_expert", "shared_experts"}:
        return "shared_expert"
    if parts & {"experts", "routed_experts", "local_experts"}:
        return "routed_expert"
    if parts & {"gate", "router", "shared_expert_gate", "shared_experts_gate"}:
        return "router"
    if parts & {"self_attn", "attention", "attn", "self_attention"}:
        return "attention"
    return "other"


def _pack(codes: torch.Tensor, bits: int) -> torch.Tensor:
    # Little-endian bit stream: eight codes form `bits` bytes, including W3.
    flat = codes.flatten()
    lanes = torch.arange(8, device=codes.device, dtype=torch.int32)
    words = (F.pad(flat, (0, -flat.numel() % 8)).reshape(-1, 8).int() << (bits * lanes)).sum(1, dtype=torch.int32)
    shifts = lanes[:bits] * 8
    packed = (words[:, None] >> shifts).to(torch.uint8).flatten()
    size = (flat.numel() * bits + 7) // 8
    return packed if size == packed.numel() else packed[:size].clone()


def _unpack(packed: torch.Tensor, count: int, bits: int) -> torch.Tensor:
    lanes = torch.arange(8, device=packed.device, dtype=torch.int32)
    shifts = lanes[:bits] * 8
    words = (F.pad(packed, (0, -packed.numel() % bits)).reshape(-1, bits).int() << shifts).sum(1, dtype=torch.int32)
    return ((words[:, None] >> (bits * lanes)) & ((1 << bits) - 1)).flatten()[:count]


@torch.no_grad()
def quantize_groupwise_asym(
    weight: torch.Tensor, bits: int, group_size: int = 64, mse_opt: bool = True,
) -> dict:
    if bits not in (2, 3, 4) or group_size <= 0:
        raise ValueError("bits must be 2, 3, or 4 and group_size must be positive")
    n, k = weight.shape
    group_count = (k + group_size - 1) // group_size
    padding = group_count * group_size - k
    if padding:
        weight = torch.cat((weight, weight[:, -1:].expand(n, padding)), dim=1)
    groups = weight.reshape(n * group_count, group_size)
    levels = (1 << bits) - 1
    search = mse_opt and bits <= 3
    ratios = torch.linspace(1.0, 0.60, 9, device=weight.device)[:, None] if search else 1.0
    codes = torch.empty_like(groups, dtype=torch.uint8)
    scales = weight.new_empty(groups.shape[0], dtype=torch.float16)
    zeros = torch.empty_like(scales)
    # Tile the search so candidate reconstructions don't scale VRAM with layer size.
    for start in range(0, groups.shape[0], 4096):
        stop = min(start + 4096, groups.shape[0])
        g = groups[start:stop].float()
        lo, hi = g.amin(dim=1), g.amax(dim=1)
        span = (hi - lo) * ratios
        scale = (span / levels).clamp_min_(2**-24).half()
        # Store the affine reconstruction offset, not an integer zero-point.
        zero = (lo + (hi - lo - span) * 0.5).half()
        scale_f, zero_f = scale.float().unsqueeze(-1), zero.float().unsqueeze(-1)
        q = ((g - zero_f) / scale_f).round_().clamp_(0, levels)
        if search:
            error = (q * scale_f + zero_f - g).square_()
            i = torch.arange(stop - start, device=g.device)
            if padding:
                last = (start + i) % group_count == group_count - 1
                error[..., -padding:].masked_fill_(last[:, None], 0)
            best = error.sum(dim=-1).argmin(dim=0)
            q, scale, zero = q[best, i], scale[best, i], zero[best, i]
        codes[start:stop] = q
        scales[start:stop] = scale
        zeros[start:stop] = zero
    return {
        "qweight": _pack(codes, bits), "scales": scales.reshape(n, group_count),
        "zeros": zeros.reshape(n, group_count), "orig_shape": (n, k),
        "bits": bits, "group_size": group_size,
    }


def dequantize_groupwise_asym(qstate: dict, dtype=torch.bfloat16) -> torch.Tensor:
    n, k = qstate["orig_shape"]
    scales, zeros = qstate["scales"], qstate["zeros"]
    size = qstate["group_size"]
    codes = _unpack(qstate["qweight"], scales.numel() * size, qstate["bits"])
    return _dequantize_groupwise_codes(codes, scales, zeros, n, k, size, dtype)


def _dequantize_groupwise_codes(codes, scales, zeros, n, k, size, dtype):
    values = codes.reshape(n, scales.shape[1], size).float()
    values.mul_(scales.unsqueeze(-1)).add_(zeros.unsqueeze(-1))
    return values.reshape(n, scales.shape[1] * size)[:, :k].to(dtype).contiguous()


class GroupwiseQuantLinear(nn.Module):
    def __init__(self, qstate: dict, bias: torch.Tensor | None = None):
        super().__init__()
        self.out_features, self.in_features = self.orig_shape = qstate["orig_shape"]
        self.bits, self.group_size = qstate["bits"], qstate["group_size"]
        qweight, scales, zeros = (qstate[name] for name in ("qweight", "scales", "zeros"))
        if self.bits in (2, 4):
            k_pad = scales.shape[1] * self.group_size
            codes = _unpack(qweight, self.out_features * k_pad, self.bits).reshape(self.out_features, k_pad)
            # Nonstandard group sizes can leave a partial word at the end of each row.
            if padding := -k_pad % (32 // self.bits):
                codes = F.pad(codes, (0, padding))
            qweight = pack_int32_k(codes, self.bits)
            scales, zeros = scales.t().contiguous(), zeros.t().contiguous()
        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales)
        self.register_buffer("zeros", zeros)
        self.register_buffer("bias", bias)

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear, bits: int, group_size: int = 64) -> "GroupwiseQuantLinear":
        qstate = quantize_groupwise_asym(linear.weight, bits, group_size)
        bias = linear.bias.detach() if linear.bias is not None else None
        return cls(qstate, bias).train(linear.training)

    def weight_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.qweight, self.scales, self.zeros))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.bits in (2, 4):
            if HAS_TRITON and x.is_cuda and x.dtype == torch.bfloat16:
                return triton_groupwise_linear(
                    x, self.qweight, self.scales, self.zeros, self.in_features, self.bits, self.group_size, self.bias,
                )
            scales, zeros = self.scales.t(), self.zeros.t()
            codes = unpack_int32_k(self.qweight, scales.shape[1] * self.group_size, self.bits)
            weight = _dequantize_groupwise_codes(codes, scales, zeros, *self.orig_shape, self.group_size, x.dtype)
            return F.linear(x, weight, self.bias)
        state = {name: getattr(self, name) for name in ("qweight", "scales", "zeros", "orig_shape", "bits", "group_size")}
        return F.linear(x, dequantize_groupwise_asym(state, x.dtype), self.bias)


PRESETS = {
    "bf16": {},
    "uniform_w8a8": dict.fromkeys(ROLES[:-1], "int8"),
    "uniform_w4": dict.fromkeys(ROLES[:-1], "w4"),
    "uniform_w2": dict.fromkeys(ROLES[:-1], "w2"),
    "selective_w4_int8": {"routed_expert": "w4", "shared_expert": "int8", "attention": "int8"},
    "selective_w2_int8": {"routed_expert": "w2", "shared_expert": "int8", "attention": "int8"},
    "selective_w4_bf16": {"routed_expert": "w4"},
    "selective_w2_bf16": {"routed_expert": "w2"},
    "selective_w2_quant_router_shared": {
        "routed_expert": "w2", "shared_expert": "w2", "router": "w2", "attention": "int8",
    },
}


def _is_qwen_moe_block(module: nn.Module) -> bool:
    if not all(hasattr(module, attr) for attr in ("experts", "gate", "top_k")):
        return False
    experts = module.experts
    return bool(len(experts)) and all(hasattr(experts[0], attr) for attr in ("gate_proj", "up_proj", "down_proj"))


@torch.no_grad()
def apply_moe_quantization(
    model: nn.Module, scheme: str, group_size: int = 64, grouped_moe: bool = False,
) -> dict:
    """Replace linears in a BF16 model; omit lm_head from linear-weight metrics."""
    if scheme not in PRESETS:
        raise ValueError(f"Unknown scheme {scheme!r}; choose from {', '.join(PRESETS)}")
    counts = dict.fromkeys(ROLES, 0)
    replaced = dict.fromkeys(ROLES, 0)
    params = packed_bytes = 0
    routed_fmt = PRESETS[scheme].get("routed_expert", "bf16")
    if grouped_moe and routed_fmt in ("bf16", "w2", "w4"):
        from .triton_grouped_moe import GroupedBF16MoEBlock, GroupedQuantMoEBlock

        moe_names = [name for name, module in model.named_modules() if name and _is_qwen_moe_block(module)]
        for name in moe_names:
            block = model.get_submodule(name)
            for expert in block.experts:
                for proj in (expert.gate_proj, expert.up_proj, expert.down_proj):
                    counts["routed_expert"] += 1
                    params += proj.weight.numel()
                    if routed_fmt != "bf16":
                        replaced["routed_expert"] += 1
            if routed_fmt == "bf16":
                grouped = GroupedBF16MoEBlock.from_qwen2_moe_block(block)
            else:
                grouped = GroupedQuantMoEBlock.from_qwen2_moe_block(block, int(routed_fmt[1:]), group_size)
            packed_bytes += grouped.weight_bytes()
            parent, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent) if parent else model, child, grouped)
    # Snapshot paths, not modules: old weights can be freed after each replacement.
    paths = [name for name, module in model.named_modules() if name and isinstance(module, nn.Linear)]
    for name in paths:
        module = model.get_submodule(name)
        role = classify_moe_module(name)
        counts[role] += 1
        if name.rsplit(".", 1)[-1] == "lm_head":
            continue
        params += module.weight.numel()
        fmt = PRESETS[scheme].get(role, "bf16")
        if fmt == "bf16":
            packed_bytes += 2 * module.weight.numel()
            continue
        if fmt == "int8":
            new = DynamicInt8Linear.from_linear(module)
            packed_bytes += new.w_q.numel() + new.w_s.numel() * new.w_s.element_size()
        else:
            new = GroupwiseQuantLinear.from_linear(module, int(fmt[1:]), group_size)
            packed_bytes += new.weight_bytes()
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, new)
        replaced[role] += 1
    return {
        "counts_by_role": counts, "replaced_by_role": replaced,
        "effective_bits": 8 * packed_bytes / params if params else 0.0,
        "packed_weight_gb": packed_bytes / 1e9, "bf16_weight_gb": 2 * params / 1e9,
    }


def observe_expert_path(model, warmup):
    """Observe the expert blocks invoked during warmup, outside timed forwards."""
    from .triton_grouped_moe import GroupedBF16MoEBlock, GroupedQuantMoEBlock

    grouped_types = (GroupedBF16MoEBlock, GroupedQuantMoEBlock)
    paths = set()

    def observe(block, args):
        paths.add("grouped" if isinstance(block, grouped_types) else "sequential")

    hooks = []
    try:
        for module in model.modules():
            if isinstance(module, grouped_types) or _is_qwen_moe_block(module):
                hooks.append(module.register_forward_pre_hook(observe))
        result = warmup()
    finally:
        for hook in hooks:
            hook.remove()
    if len(paths) != 1:
        raise ValueError(f"Missing or mixed expert execution during warmup: {sorted(paths)}")
    return paths.pop(), result
