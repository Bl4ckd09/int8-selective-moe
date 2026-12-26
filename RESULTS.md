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

Isolates launch-overhead reduction (`bf16_seq` vs `bf16_grouped`) from memory-bandwidth quantization gains (`selective_w4/w2_int8` and `selective_w4/w2_bf16` vs `bf16_grouped`) on `Qwen/Qwen1.5-MoE-A2.7B-Chat` (`128`-token prompt -> `64` greedy decode steps with `use_cache=True`, Modal L40S).

| Arm | Batch | Prefill tok/s | Decode tok/s | ms/step | Peak VRAM (GB) | Decode vs `bf16_grouped` | Decode vs `bf16_seq` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bf16_seq` | 1 / 8 / 32 | 686 / 5006 / 14847 | 7.6 / 52.0 / 179.3 | 130.9 / 154.0 / 178.5 | 28.73 / 29.36 / 31.54 | 0.21x / 0.19x / 0.24x | 1.00x |
| `bf16_grouped` | 1 / 8 / 32 | 2757 / 14980 / 25413 | 36.6 / 273.6 / 745.1 | 27.3 / 29.2 / 42.9 | 28.73 / 29.36 / 31.54 | 1.00x | 4.82x / 5.26x / 4.16x |
| `selective_w4_int8` | 1 / 8 / 32 | 2976 / 20580 / 27697 | 23.9 / 189.4 / 767.9 | 41.9 / 42.2 / 41.7 | 9.63 / 10.27 / 12.44 | 0.65x / 0.69x / 1.03x | 3.14x / 3.64x / 4.28x |
| `selective_w2_int8` | 1 / 8 / 32 | 3008 / 21512 / **28933** | 23.7 / 191.6 / 768.4 | 42.2 / 41.8 / 41.6 | 6.51 / 7.14 / **9.31** | 0.65x / 0.70x / 1.03x | 3.12x / 3.68x / 4.29x |
| `selective_w4_bf16` | 1 / 8 / 32 | **4411** / 18699 / 24867 | **36.0 / 286.9 / 1121.1** | 27.8 / 27.9 / 28.5 | 10.83 / 11.46 / 13.63 | 0.98x / **1.05x / 1.50x** | 4.74x / 5.52x / **6.25x** |
| `selective_w2_bf16` | 1 / 8 / 32 | **4422** / 19524 / 26061 | **36.2 / 290.6 / 1146.7** | 27.6 / 27.5 / **27.9** | 7.71 / 8.35 / 10.52 | 0.99x / **1.06x / 1.54x** | 4.76x / 5.59x / **6.40x** |

Key findings:
1. Keeping attention and shared experts in BF16 (`selective_w4_bf16` / `selective_w2_bf16`, +1.2 GB VRAM) removes the dynamic INT8 activation-quantization tax at low batch sizes: decode matches `bf16_grouped` at `batch=1` (`36.2` vs `36.6 tok/s`, 3.7x less VRAM), beats it at `batch=8` (`290.6` vs `273.6`), and reaches **1,121-1,147 tok/s** at `batch=32` (**1.50x-1.54x faster than `bf16_grouped`**, **6.25x-6.40x faster than `bf16_seq`**).
2. `selective_w2_int8` / `selective_w4_int8` remain best for maximum prefill throughput at large batch (`28,933 tok/s` at `batch=32`) and lowest absolute VRAM (`6.51-9.31 GB`).

## Track E: Cross-Model Validation on OLMoE-1B-7B (`results/moe_olmoe_l40s.json`)

Model: `allenai/OLMoE-1B-7B-0924-Instruct` (6.9B total params, 16 layers, 64 routed experts per layer, top-8 routing, **no shared experts**), evaluated with grouped Triton MoE on WikiText-2 test (`16,384` tokens, Modal L40S).

| Scheme | WikiText-2 PPL | Grouped tok/s | Speedup vs BF16 | Peak VRAM (GB) | Eff. bits/wt | Probes (`17*24`, Python, Tokyo) |
|---|---:|---:|---:|---:|---:|---|
| `bf16` (grouped) | 14.10 | 15374.3 | 1.00x | 14.10 | 16.00 | valid / valid / Tokyo |
| `uniform_w4` | 14.57 | 20665.1 | 1.34x | 4.46 | 4.50 | valid / valid / Tokyo |
| `selective_w4_int8` | **14.40** | 22156.1 | **1.44x** | 4.58 | 4.64 | 408 / valid / Tokyo |
| `selective_w2_int8` | **24.97** | **23203.3** | **1.51x** | **2.97** | **2.72** | loops / valid / Tokyo |
| `selective_w2_quant_router_shared` | 31.79 | 22852.5 | 1.49x | 2.96 | 2.72 | loops / valid / Tokyo |
| `uniform_w2` | 2854.77 | 21098.4 | 1.37x | 2.78 | 2.50 | gibberish / gibberish / gibberish |

Cross-model takeaway:
1. The selective 2-bit rescue generalizes to OLMoE-1B-7B: `uniform_w2` collapses to **2854.77 PPL** (`"High High High..."`), while `selective_w2_int8` cuts PPL **114x** to **24.97** at **2.97 GB VRAM** (4.76x smaller) and **1.51x** grouped BF16 speed.
2. Because OLMoE has no shared experts, `selective_w2_quant_router_shared` isolates router quantization alone (31.79 vs 24.97 PPL, +6.82 PPL), while attention protection drives the main 90x rescue (2854.77 -> 31.79 PPL). On Qwen1.5-MoE (with shared experts), shared experts + router are the critical collapse boundary (15.98 vs 3331.64 PPL).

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
