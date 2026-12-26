"""Benchmark fused groupwise W4A16/W2A16 at CUDA MoE and LLM shapes (M, N, K)."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import linear

from .bench_int8 import REPEATS, WARMUP, _latency_ms
from .selective_moe import GroupwiseQuantLinear, dequantize_groupwise_asym, quantize_groupwise_asym
from .triton_lowbit_kernel import HAS_TRITON


SHAPES = (
    (1, 1408, 2048), (16, 1408, 2048), (64, 1408, 2048), (512, 1408, 2048),
    (16, 2048, 1408), (16, 4096, 4096), (512, 4096, 4096), (2048, 4096, 4096),
)
GROUP_SIZE = 64


def _benchmark_shape(m, n, k):
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    w = torch.empty((n, k), device=x.device, dtype=x.dtype).uniform_(-k**-0.5, k**-0.5)
    bf16_ms = _latency_ms(torch.cuda, lambda: linear(x, w))
    bf16_out = linear(x, w).float()
    io_bytes = 2 * m * (k + n)
    w_bytes = w.numel() * w.element_size()
    for bits in (4, 2):
        state = quantize_groupwise_asym(w, bits, GROUP_SIZE)
        fused = GroupwiseQuantLinear(state)

        def dequant():
            return linear(x, dequantize_groupwise_asym(state))

        dequant_ms = _latency_ms(torch.cuda, dequant)
        ref = dequant().float()
        fused_ms = _latency_ms(torch.cuda, lambda: fused(x))
        fused_out = fused(x).float()
        packed_bytes = fused.weight_bytes()
        for method, ms, out, weight_traffic in (
            ("bf16_cublas", bf16_ms, bf16_out, w_bytes),
            ("pytorch_dequant", dequant_ms, ref, packed_bytes + 2 * w_bytes),
            (f"triton_fused_w{bits}", fused_ms, fused_out, packed_bytes),
        ):
            yield {
                "m": m, "n": n, "k": k, "bits": bits, "method": method,
                "latency_ms": ms,
                "speedup_vs_bf16": bf16_ms / ms,
                "speedup_vs_pytorch_dequant": dequant_ms / ms,
                "max_abs_err": (out - ref).abs().amax().item() if out is not ref else 0.0,
                "effective_gb_s": (io_bytes + weight_traffic) / (ms * 1e6),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Path to the results JSON")
    args = parser.parse_args()
    if not (torch.cuda.is_available() and HAS_TRITON):
        parser.error("Track C requires CUDA and Triton")

    torch.manual_seed(0)
    with torch.inference_mode():
        results = [row for shape in SHAPES for row in _benchmark_shape(*shape)]
    payload = {
        "gpu": torch.cuda.get_device_name(), "shape_order": ["M", "N", "K"],
        "group_size": GROUP_SIZE, "warmup_iterations": WARMUP, "timed_iterations": REPEATS,
        "latency_statistic": "median",
        "error_reference": "PyTorch dequant + BF16 linear at the row's bit width",
        "effective_bandwidth": "Logical input + output + stored weights (including metadata), plus "
                               "one BF16 weight write and read for pytorch_dequant; not measured DRAM traffic",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
