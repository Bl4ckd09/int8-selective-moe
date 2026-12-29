"""Symmetric INT8 quantization and its integer-accumulation reference."""

import torch
from torch import nn

from .triton_int8_kernel import HAS_TRITON, triton_dynamic_int8_linear


def _quantize_rows(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    values = tensor.float()
    if values.shape[-1] == 0:
        return values.to(torch.int8), values.new_full(values.shape[:-1], 1e-8)
    scales = (values.abs().amax(dim=-1) / 127).clamp_min_(1e-8)
    codes = (values / scales.unsqueeze(-1)).round_().clamp_(-127, 127)
    return codes.to(torch.int8), scales


def quantize_weights_int8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _quantize_rows(weight)


def quantize_activations_per_row_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _quantize_rows(x)


def int8_linear_ref(
    x: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    x_q, x_s = quantize_activations_per_row_ref(x)
    # CUDA has no general int32 matmul. FP64 represents the integer products
    # and their sums exactly, without the shape restrictions of torch._int_mm.
    acc_dtype = torch.float64 if x.is_cuda else torch.int32
    acc = x_q.to(acc_dtype) @ w_q.to(acc_dtype).T
    result = acc.float().mul_(x_s.unsqueeze(-1)).mul_(w_s)
    if bias is not None:
        result.add_(bias)
    if x.dtype == torch.float16 or (x.device.type == "cpu" and x.dtype == torch.float32):
        return result.to(x.dtype)
    return result.to(torch.bfloat16)


class DynamicInt8Linear(nn.Module):
    def __init__(self, w_q: torch.Tensor, w_s: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        self.out_features, self.in_features = w_q.shape
        self.register_buffer("w_q", w_q)
        self.register_buffer("w_s", w_s)
        self.register_buffer("bias", bias)

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear) -> "DynamicInt8Linear":
        w_q, w_s = quantize_weights_int8(linear.weight)
        bias = linear.bias.detach() if linear.bias is not None else None
        return cls(w_q, w_s, bias).train(linear.training)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and HAS_TRITON:
            return triton_dynamic_int8_linear(x, self.w_q, self.w_s, self.bias)
        return int8_linear_ref(x, self.w_q, self.w_s, self.bias)
