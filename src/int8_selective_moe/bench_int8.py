"""Benchmark CUDA linear layers at LLM/MoE shapes, ordered (M, N, K)."""

import argparse
from . import provenance
from pathlib import Path
from statistics import median


SHAPES = (
    (16, 4096, 4096),
    (64, 4096, 4096),
    (512, 4096, 4096),
    (2048, 2048, 2048),
    (2048, 4096, 4096),
    (2048, 4096, 14336),
    (4096, 4096, 4096),
    (4096, 2048, 5632),
)
WARMUP = 25
REPEATS = 100


def _latency_ms(cuda, run):
    # Warm up kernel compilation and Triton autotuning before recording events.
    for _ in range(WARMUP):
        run()
    cuda.synchronize()

    events = [
        (cuda.Event(enable_timing=True), cuda.Event(enable_timing=True))
        for _ in range(REPEATS)
    ]
    for start, end in events:
        start.record()
        run()
        end.record()
    events[-1][1].synchronize()
    return median(start.elapsed_time(end) for start, end in events)


def _benchmark_shape(torch, m, n, k):
    from .int8_linear import DynamicInt8Linear, quantize_activations_per_row_ref

    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    linear = torch.nn.Linear(k, n, bias=False, device=x.device, dtype=x.dtype)
    triton_linear = DynamicInt8Linear.from_linear(linear)
    # CUDA _int_mm needs >16 left rows. For M=16 compute the same dot
    # as W @ X.T and transpose the accumulator, without padding the workload.
    w_q = triton_linear.w_q
    w_s = triton_linear.w_s
    w_q_t = w_q.t()

    def bf16():
        return torch.nn.functional.linear(x, linear.weight)

    def triton_int8():
        return triton_linear(x)

    def torch_int8():
        x_q, x_s = quantize_activations_per_row_ref(x)
        acc = torch._int_mm(w_q, x_q.t()).t() if m == 16 else torch._int_mm(x_q, w_q_t)
        return acc.float().mul_(x_s[:, None]).mul_(w_s).to(x.dtype)

    baseline_ms = _latency_ms(torch.cuda, bf16)
    ref = bf16().float().flatten()
    ref_norm = ref.norm()
    results = []
    for method, run in (
        ("bf16_cublas", bf16),
        ("triton_dyn_int8", triton_int8),
        ("torch_int_mm", torch_int8),
    ):
        if method == "bf16_cublas":
            latency = baseline_ms
            max_abs, rel_l2, cosine = 0.0, 0.0, 1.0
        else:
            latency = _latency_ms(torch.cuda, run)
            out = run().float().flatten()
            diff = out - ref
            max_abs = diff.abs().amax().item()
            rel_l2 = (diff.norm() / ref_norm).item()
            cosine = (out.dot(ref) / (out.norm() * ref_norm)).clamp(-1, 1).item()
        results.append({
            "m": m,
            "n": n,
            "k": k,
            "method": method,
            "latency_ms": latency,
            "max_abs_err": max_abs,
            "rel_l2_err": rel_l2,
            "cosine_sim": cosine,
            "speedup": baseline_ms / latency,
            "tflops": 2 * m * n * k / (latency * 1e9),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Path to the results JSON")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")


    import torch

    if not torch.cuda.is_available():
        parser.error("Track A requires CUDA")

    from .triton_int8_kernel import HAS_TRITON

    if not HAS_TRITON:
        parser.error("Track A requires Triton; a reference fallback is not benchmarked")
    if not hasattr(torch, "_int_mm"):
        parser.error("Track A requires a PyTorch build with torch._int_mm")

    evidence = provenance.begin("int8", args)
    torch.manual_seed(args.seed)
    results = []
    with torch.inference_mode():
        for m, n, k in SHAPES:
            results.extend(_benchmark_shape(torch, m, n, k))

    payload = {
        "gpu": torch.cuda.get_device_name(),
        "shape_order": ["M", "N", "K"],
        "warmup_iterations": WARMUP,
        "timed_iterations": REPEATS,
        "torch_int_mm_m16": "W @ X.T, then transpose the accumulator (CUDA left rows must exceed 16)",
        "latency_statistic": "median",
        "results": results,
    }
    provenance.write(args.output, payload, evidence)


if __name__ == "__main__":
    main()
