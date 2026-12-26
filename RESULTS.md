# Results: Dynamic INT8 Triton Linear & Selective-Bit MoE Quantization on Modal L40S

Two GPU quantization benchmarks run on Modal NVIDIA L40S (`$1.99/hr`, `test-for-sun`). Total GPU spend across both tracks: **~$0.45** (2m03s Track A including image build + 12m49s Track B).

## Track A: Dynamic INT8 Triton Linear (`results/int8_bench_l40s.json`)

Compares `F.linear` (BF16 cuBLAS), our fused Triton W8A8 dynamic INT8 kernel (`triton_dyn_int8`: ahead-of-time per-channel INT8 weights + runtime Triton per-row INT8 activation quantization + autotuned Triton INT8 matmul returning BF16), and `torch._int_mm` with PyTorch dynamic per-row quantization.

| Shape `(M, N, K)` | BF16 ms (TFLOPS) | Triton W8A8 ms (TFLOPS) | Speedup vs BF16 | `torch._int_mm` ms | Triton vs `torch._int_mm` | Rel L2 | Cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| `(16, 4096, 4096)` | 0.022 (25.0) | 0.073 (7.4) | 0.30x | 0.084 | 1.15x | 0.0101 | 0.99995 |
| `(64, 4096, 4096)` | 0.032 (67.7) | 0.078 (27.6) | 0.41x | 0.083 | 1.06x | 0.0099 | 0.99995 |
| `(512, 4096, 4096)` | 0.070 (246.7) | 0.077 (223.7) | 0.91x | 0.137 | 1.78x | 0.0098 | 0.99995 |
| `(2048, 2048, 2048)` | 0.074 (233.0) | 0.077 (223.7) | 0.96x | 0.172 | 2.23x | 0.0095 | 0.99996 |
| `(2048, 4096, 4096)` | 0.259 (265.3) | **0.158 (435.8)** | **1.64x** | 0.500 | **3.16x** | 0.0098 | 0.99995 |
| `(2048, 4096, 14336)` | 1.087 (221.2) | **0.655 (367.0)** | **1.66x** | 2.880 | **4.40x** | 0.0104 | 0.99995 |
| `(4096, 4096, 4096)` | 0.571 (240.5) | **0.334 (411.1)** | **1.71x** | 1.219 | **3.65x** | 0.0098 | 0.99995 |
| `(4096, 2048, 5632)` | 0.354 (266.7) | **0.239 (396.0)** | **1.49x** | 1.662 | **6.95x** | 0.0100 | 0.99995 |

Key findings:
1. On compute-bound prefill shapes (`M >= 2048`, `N, K >= 4096`), `triton_dyn_int8` beats BF16 cuBLAS by **1.49x to 1.71x** (peaking at **435.8 TFLOPS** vs 265.3 TFLOPS) and beats `torch._int_mm` by **3.16x to 6.95x** while keeping `0.99995` cosine similarity (`rel_l2 <= 0.0104`).
2. On launch-bound decode shapes (`M <= 64`), BF16 cuBLAS stays faster (0.022-0.032 ms vs 0.073-0.078 ms) because the extra dynamic activation quantization kernel and Triton launch overhead exceed the Tensor Core savings.

## Track B: Selective-Bit MoE Quantization (`results/moe_selective_l40s.json`)

Model: `Qwen/Qwen1.5-MoE-A2.7B-Chat` (14.3B total params, 24 layers, 60 routed experts + 1 shared expert + router + attention per layer).
Eval: WikiText-2 test perplexity over 32 chunks x 512 tokens (`16,384` input tokens, `16,352` scored tokens) plus 3 greedy generation probes (`math`, `code`, `factual`). Group size = 64 with MSE-optimal clip search for 2-bit and 3-bit weights.

| Scheme | Routed | Shared + Attn | Router | WikiText-2 PPL | Peak VRAM (GB) | Packed Weights (GB) | Eff. bits/wt | Probes (`17*24`, Python, Tokyo) |
|---|---|---|---|---:|---:|---:|---:|---|
| `bf16` | BF16 | BF16 | BF16 | 9.62 | 29.42 | 27.39 | 16.00 | 408 / valid / Tokyo |
| `uniform_w8a8` | INT8 | INT8 | INT8 | 12.01 | 15.76 | 13.72 | 8.02 | 408 / valid / Tokyo |
| `uniform_w4` | W4 | W4 | W4 | 10.24 | 9.76 | 7.70 | 4.50 | 408 / valid / Tokyo |
| `selective_w4_int8` | W4 | INT8 | BF16 | **9.99** | 10.31 | 8.25 | 4.82 | 408 / valid / Tokyo |
| `selective_w2_int8` | W2 | INT8 | BF16 | **15.98** | **7.19** | **5.13** | **3.00** | **408 / valid / Tokyo** |
| `uniform_w2` | W2 | W2 | W2 | 1661.53 | 6.32 | 4.28 | 2.50 | gibberish / gibberish / gibberish |
| `selective_w2_quant_router_shared` | W2 | Shared W2, Attn INT8 | W2 | 3331.64 | 6.60 | 4.56 | 2.66 | empty / empty / empty |

Key findings:
1. **Selective 2-bit MoE prevents catastrophic collapse.** Quantizing all linear layers to 2-bit (`uniform_w2`, 2.50 bits/wt) explodes perplexity from 9.62 to **1661.53** and produces pure gibberish. Keeping shared experts and attention at dynamic INT8 and the router at BF16 (`selective_w2_int8`, 3.00 bits/wt) cuts perplexity **104x** down to **15.98**, shrinks peak VRAM **4.09x** (29.42 GB -> **7.19 GB**), and gets all three probes right (`17 * 24 = 408`, valid Python `max()` function, `Tokyo`).
2. **Protecting shared experts and the router is the critical lever.** The ablation `selective_w2_quant_router_shared` keeps attention at INT8 but drops shared experts and the router to 2-bit. Perplexity collapses to **3331.64** with immediate EOS on all probes, proving that spending just **0.34 extra bits/weight** (0.58 GB) on shared experts and the router accounts for the entire recovery.
3. **Selective 4-bit + INT8 nears lossless BF16.** `selective_w4_int8` hits **9.99 PPL** (+0.37 over BF16) at **10.31 GB** peak VRAM (2.85x smaller than BF16), beating `uniform_w4` (10.24 PPL).
4. **End-to-end kernel progression (`results/moe_fused_l40s.json`, `results/moe_grouped_l40s.json`).** Replacing PyTorch on-the-fly dequantization with per-expert fused Triton cut HBM weight round-trips (`1.44x-1.48x`), and collapsing the 60-expert sequential loop into 2 grouped Triton launches per layer (`gate_up` + `down`, 48 launches total instead of 4,320) delivered **5.09x to 5.32x end-to-end throughput over stock HF BF16** on Modal L40S:

| Scheme (L40S, 16,384 tokens) | Unfused PyTorch tok/s | Per-Expert Triton tok/s | Grouped MoE Triton tok/s | Speedup vs BF16 | Peak VRAM (GB) | WikiText-2 PPL |
|---|---:|---:|---:|---:|---:|---:|
| `bf16` (HF sequential 60 experts) | 2718.0 | 2718.0 | 2718.0 | 1.00x | 29.42 | 9.62 |
| `selective_w4_int8` | 882.0 | 1271.5 | **13824.8** | **5.09x** | 10.32 | 9.99 |
| `selective_w2_int8` | 857.8 | 1270.4 | **14451.8** | **5.32x** | **7.19** | 16.04 |

## Track C: Fused Triton W4A16 / W2A16 Microbenchmark (`results/lowbit_bench_l40s.json`)

Compares `triton_fused_w4` and `triton_fused_w2` (K-packed int32 weights dequantized in registers inside `tl.dot`) against PyTorch unpacked dequant (`pytorch_dequant`) and BF16 cuBLAS across Qwen1.5-MoE expert shapes (`1408x2048`, `2048x1408`) and dense LLM shapes (`4096x4096`). Max absolute error vs PyTorch dequant reference is **0.00000** across all 8 shapes and both bit widths.

| Shape `(M, N, K)` | Bits | PyTorch dequant ms | Fused Triton ms | Speedup vs PyTorch | BF16 cuBLAS ms |
|---|---:|---:|---:|---:|---:|
| `(1, 1408, 2048)` | 4 / 2 | 0.105 / 0.104 | **0.051 / 0.051** | **2.06x / 2.04x** | 0.014 |
| `(16, 1408, 2048)` | 4 / 2 | 0.104 / 0.103 | **0.051 / 0.051** | **2.02x / 2.02x** | 0.016 |
| `(512, 1408, 2048)` | 4 / 2 | 0.103 / 0.110 | **0.052 / 0.052** | **1.98x / 2.10x** | 0.020 |
| `(16, 2048, 1408)` | 4 / 2 | 0.111 / 0.105 | **0.051 / 0.050** | **2.16x / 2.10x** | 0.015 |
| `(16, 4096, 4096)` | 4 / 2 | 0.659 / 0.587 | **0.051 / 0.050** | **12.88x / 11.69x** | 0.022 |
| `(512, 4096, 4096)` | 4 / 2 | 0.642 / 0.608 | **0.112 / 0.097** | **5.75x / 6.25x** | 0.070 |
| `(2048, 4096, 4096)` | 4 / 2 | 0.891 / 0.822 | **0.402 / 0.374** | **2.21x / 2.20x** | 0.263 |

## Track D: Grouped-BF16 Baseline & KV-Cache Autoregressive Decode (`results/moe_decode_l40s.json`)

Isolates launch-overhead reduction (`bf16_seq` vs `bf16_grouped`, both BF16) from memory-bandwidth quantization gains (`selective_w4_int8` and `selective_w2_int8` vs `bf16_grouped`) on `Qwen/Qwen1.5-MoE-A2.7B-Chat` (`128`-token prompt -> `64` greedy decode steps with `use_cache=True`, Modal L40S).

| Arm | Batch | Prefill tok/s | Decode tok/s | ms/step | Peak VRAM (GB) | Decode vs `bf16_grouped` | Decode vs `bf16_seq` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bf16_seq` | 1 / 8 / 32 | 771 / 5500 / 15328 | 8.9 / 60.6 / 205.0 | 112.7 / 132.0 / 156.1 | 28.73 / 29.36 / 31.54 | 0.21x / 0.24x / 0.31x | 1.00x |
| `bf16_grouped` | 1 / 8 / 32 | 2487 / 13406 / 24547 | 43.4 / 255.6 / 670.5 | 23.0 / 31.3 / 47.7 | 28.73 / 29.36 / 31.54 | 1.00x | 4.88x / 4.22x / 3.27x |
| `selective_w4_int8` | 1 / 8 / 32 | **3415 / 20832 / 27375** | 28.4 / 227.6 / **918.3** | 35.3 / 35.1 / **34.8** | 9.64 / 10.27 / **12.44** | 0.65x / 0.89x / **1.37x** | 3.19x / 3.76x / **4.48x** |
| `selective_w2_int8` | 1 / 8 / 32 | **3622 / 21965 / 28447** | 28.1 / 225.4 / **890.5** | 35.6 / 35.5 / **35.9** | 6.51 / 7.14 / **9.31** | 0.65x / 0.88x / **1.33x** | 3.16x / 3.72x / **4.34x** |

Key findings:
1. Grouping the 60 experts in BF16 alone (`bf16_grouped`) yields 3.27x-4.88x decode speedup over stock HF sequential BF16.
2. Against `bf16_grouped`, selective W4/W2 beats BF16 on prefill at every batch size (**1.12x-1.64x**) and crosses over on decode by `batch=32` (**918.3 tok/s** W4 = **1.37x** faster at 2.54x less VRAM; **890.5 tok/s** W2 = **1.33x** faster at 3.39x less VRAM), where active expert weight reads saturate HBM bandwidth. At `batch=1`, `bf16_grouped` stays faster (`43.4` vs `28.4 tok/s`) because dynamic INT8 activation quantization on attention and shared experts adds per-step launch overhead.

## Reproduce

```bash
uv run --extra dev pytest -v
PYTHONPATH=src modal-pick run modal_app.py --mode int8
PYTHONPATH=src modal-pick run modal_app.py --mode lowbit
PYTHONPATH=src modal-pick run modal_app.py --mode moe
PYTHONPATH=src modal-pick run modal_app.py --mode moe --grouped --schemes bf16,selective_w4_int8,selective_w2_int8
PYTHONPATH=src modal-pick run modal_app.py --mode decode
PYTHONPATH=src uv run python -m int8_selective_moe.report results/
uv run --extra dev python scripts/plot_results.py
```
