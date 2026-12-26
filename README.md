# int8-selective-moe

Two inference benchmarks on an NVIDIA L40S (budget estimate: $1.99/hour).

- **Track A: dynamic W8A8.** Quantize weights once to symmetric INT8 per output channel. At inference, one Triton kernel quantizes activations per row; an autotuned Tensor Core matmul reads row-major `[N, K]` weights as `W.T` by stride, accumulates INT32, then dequantizes and adds bias in FP32 before returning BF16. The benchmark compares against BF16 cuBLAS and dynamic `torch._int_mm` using 25 warmups and the median of 100 CUDA-event timings. Shapes are `(M, N, K)`. For `M=16`, `torch._int_mm` computes `W @ X.T` and transposes the accumulator because the CUDA API requires more than 16 left rows.
- **Track B: selective MoE.** Quantize `Qwen/Qwen1.5-MoE-A2.7B-Chat` by module role. Low-bit weights are stored as a packed bit stream with FP16 scales and affine offsets (64 weights per group by default, padded along K). W2/W3 search nine clip ratios to minimize per-group squared reconstruction error; this is affine quantization, not the IQ2/Q2_K format. Each low-bit linear dequantizes for its forward pass without retaining unpacked weights. This saves resident weight memory, not necessarily time.

| Scheme | Routed experts | Shared experts | Router (incl. shared gate) | Attention |
| --- | --- | --- | --- | --- |
| `bf16` | BF16 | BF16 | BF16 | BF16 |
| `uniform_w8a8` | INT8 | INT8 | INT8 | INT8 |
| `uniform_w4` | W4 | W4 | W4 | W4 |
| `uniform_w2` | W2 | W2 | W2 | W2 |
| `selective_w4_int8` | W4 | INT8 | BF16 | INT8 |
| `selective_w2_int8` | W2 | INT8 | BF16 | INT8 |
| `selective_w2_quant_router_shared` | W2 | W2 | W2 | INT8 |

`lm_head` and other unclassified linears remain BF16 in every scheme. Linear-weight size and effective bits exclude `lm_head`, bias, embeddings, and non-linear weights; they include padding and quantization metadata. Uniform W4 therefore uses fewer bits than selective W4, which trades memory for higher precision outside routed experts.

Track B evaluates WikiText-2 raw test perplexity on 32 non-overlapping 512-token chunks (4 with `--smoke`). The first token of each chunk has no preceding context and is not scored. Throughput covers warmed forwards; peak allocated VRAM covers evaluation, not loading, conversion, warmup, or generation. JSON includes the math, code, and factual greedy completions for each scheme.

## Reproduce

Use `uv` with Python 3.11. The local test path uses CPU Torch; CUDA and Triton are not needed. Intel macOS uses the last compatible Torch wheel.

```sh
uv run --extra dev pytest -v
python3 -m py_compile modal_app.py src/int8_selective_moe/*.py
```

Authenticate Modal first. If you do not have the `modal-pick` wrapper, use `uv run --extra modal modal run` instead of `modal-pick run`.

```sh
PYTHONPATH=src modal-pick run modal_app.py --mode int8
PYTHONPATH=src modal-pick run modal_app.py --mode moe
PYTHONPATH=src modal-pick run modal_app.py --mode moe --schemes 'bf16,selective_w2_int8' --smoke
uv run python -m int8_selective_moe.report results/
```

Modal caches Hugging Face downloads in `int8-selective-moe-hf-cache` and writes results locally to `results/int8_bench_l40s.json` and `results/moe_selective_l40s.json`. Smoke and full runs use the same result filename; keep copies if comparing them. On an existing CUDA machine with the GPU dependencies listed in `modal_app.py`, run either `python -m int8_selective_moe.bench_int8 --output PATH` or `python -m int8_selective_moe.bench_moe --output PATH`; the latter accepts space-separated `--schemes` and `--smoke`.
