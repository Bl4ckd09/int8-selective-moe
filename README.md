# int8-selective-moe

Five GPU quantization benchmarks on an NVIDIA L40S (Modal, `$1.99/hr`): Dynamic INT8 Triton W8A8 linear, selective-bit MoE quantization on `Qwen/Qwen1.5-MoE-A2.7B-Chat`, fused W4A16/W2A16 Triton dequant-GEMM, grouped-MoE KV-cache decode, and cross-model validation on `allenai/OLMoE-1B-7B-0924-Instruct`. Full tables live in [RESULTS.md](RESULTS.md).

![Selective MoE L40S benchmarks](results/selective_moe_l40s.png)

## Headline L40S results

These historical runs lack commit and checkpoint records. The chart and tables use the original JSON files.

- Dynamic INT8 beat BF16 on four of eight shapes (1.48x to 1.71x throughput) and lost on four (0.30x to 0.96x). The fastest measured INT8 shape reached 435.8 TOPS. The tests reused inputs and weights without flushing L2.
- **Selective 2-bit MoE rescue (Tracks B & E):** Uniform 2-bit collapses to gibberish on both models (`1661.53` PPL on Qwen1.5-MoE, `2854.77` PPL on OLMoE-1B-7B). Keeping routed experts at 2-bit while protecting attention, router, and shared experts (`selective_w2_int8`) rescues PPL **104x** on Qwen1.5-MoE (`15.98` PPL, `7.19 GB` VRAM, 4.09x cut) and **114x** on OLMoE-1B-7B (`24.97` PPL, `2.97 GB` VRAM, 4.76x cut).
- At batch 32, grouped W4 and W2 with BF16 attention and shared experts reached 1,121 and 1,147 tokens/s respectively, compared with 745 for grouped BF16 and 179 for sequential BF16. At batch 1 they reached 36.0 and 36.2 versus 36.6 for grouped BF16. Each setting used one timed sequence with synthetic prompts. The warmup KV cache could inflate historical peak memory readings.

## Tracks

- **Track A: dynamic W8A8.** Quantize weights once to symmetric INT8 per output channel. At inference, one Triton kernel quantizes activations per row; an autotuned Tensor Core matmul reads row-major `[N, K]` weights as `W.T` by stride, accumulates INT32, then dequantizes and adds bias in FP32 before returning BF16. The benchmark compares against BF16 cuBLAS and dynamic `torch._int_mm` using 25 warmups and the median of 100 CUDA-event timings. Shapes are `(M, N, K)`. For `M=16`, `torch._int_mm` computes `W @ X.T` and transposes the accumulator because the CUDA API requires more than 16 left rows.
- **Track B: selective MoE.** Quantize `Qwen/Qwen1.5-MoE-A2.7B-Chat` by module role. Low-bit weights use FP16 scales and affine offsets (64 weights per group by default, padded along K). W2/W3 search nine clip ratios to minimize per-group squared reconstruction error; this is affine quantization, not the IQ2/Q2_K format. W2/W4 fuse dequantization and GEMM for CUDA BF16 inputs with Triton. W3 and unsupported devices or input dtypes unpack weights for each forward.
- **Track C: fused W4A16/W2A16.** Compare fused Triton with BF16 cuBLAS and PyTorch dequantization followed by BF16 GEMM at MoE and LLM shapes. Error and PyTorch speedup use the dequantization reference at the same bit width. Effective bandwidth counts logical input, output, and weight traffic, not measured DRAM traffic.
- **Track D: grouped-BF16 baseline & KV-cache decode.** Compare `bf16_seq`, `bf16_grouped`, `selective_w4_int8`, `selective_w2_int8`, `selective_w4_bf16`, and `selective_w2_bf16` on `128`-token prefill followed by `64` greedy decode steps (`use_cache=True`, `batch=1, 8, 32`).
- **Track E: cross-model OLMoE validation.** Run the same selective-bit schemes with grouped Triton MoE on `allenai/OLMoE-1B-7B-0924-Instruct` (64 routed experts, top-8, no shared experts).

| Scheme | Routed experts | Shared experts | Router (incl. shared gate) | Attention |
| --- | --- | --- | --- | --- |
| `bf16` | BF16 | BF16 | BF16 | BF16 |
| `uniform_w8a8` | INT8 | INT8 | INT8 | INT8 |
| `uniform_w4` | W4 | W4 | W4 | W4 |
| `uniform_w2` | W2 | W2 | W2 | W2 |
| `selective_w4_int8` | W4 | INT8 | BF16 | INT8 |
| `selective_w2_int8` | W2 | INT8 | BF16 | INT8 |
| `selective_w4_bf16` | W4 | BF16 | BF16 | BF16 |
| `selective_w2_bf16` | W2 | BF16 | BF16 | BF16 |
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
PYTHONPATH=src modal-pick run modal_app.py --mode lowbit
PYTHONPATH=src modal-pick run modal_app.py --mode moe --grouped --schemes bf16,selective_w4_int8,selective_w2_int8
PYTHONPATH=src modal-pick run modal_app.py --mode moe --grouped --model allenai/OLMoE-1B-7B-0924-Instruct --schemes bf16,uniform_w4,uniform_w2,selective_w4_int8,selective_w2_int8,selective_w2_quant_router_shared
PYTHONPATH=src modal-pick run modal_app.py --mode decode
uv run python -m int8_selective_moe.report results/
uv run --extra dev python scripts/plot_results.py
```

Modal stores each new result in `results/runs/<run_id>/`. Run `PYTHONPATH=src python -m int8_selective_moe.report results/runs/<run_id>` to inspect it. The commands above for `results/` and the plot still read the historical files.

Commit source edits before launching. Pass `--seed` to override the default of zero. On a CUDA machine with the dependencies in `modal_app.py`, use `PYTHONPATH=src python -m int8_selective_moe.bench_<mode> --output PATH` with a new path. Model benchmarks resolve a Hugging Face revision online and reuse it across arms. The report records the revision and token hashes. It does not hash the model weights.

The loader checks the result and configuration digests. These detect accidental changes. Anyone who can rewrite a file can also recompute its digests.

New runs record elapsed seconds and the expert path observed during warmup. With `--grouped`, BF16, W4 and W2 use grouped blocks. W8A8 still uses sequential experts. This field describes the routing implementation. It does not certify a specific GPU kernel.

The loader checks the expected rows and recomputes rates from recorded times. Runs under `results/runs/` that lack required timing or routing fields fail validation. The original JSON files in `results/` remain available as unverified historical results.
