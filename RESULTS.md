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
4. **Throughput note.** `GroupwiseQuantLinear` dequantizes packed 2-bit/4-bit weights in PyTorch on the fly (`~810-882 tok/s` vs `2739 tok/s` BF16). A fused W2A16/W4A16 dequant-GEMM kernel (Marlin or Triton) is needed to turn the 4x memory reduction into a decode speedup.

## Reproduce

```bash
uv run --extra dev pytest -v
PYTHONPATH=src modal-pick run modal_app.py --mode int8
PYTHONPATH=src modal-pick run modal_app.py --mode moe
PYTHONPATH=src uv run python -m int8_selective_moe.report results/
```
