# Sprint Contract: int8-selective-moe

Build a clean, reproducible GPU benchmark repo in this directory with two tracks:
- **Track A**: Fused Dynamic INT8 Triton linear kernel (ahead-of-time per-channel INT8 weights + runtime per-row INT8 activations + Triton W8A8 matmul returning BF16).
- **Track B**: Selective-bit MoE quantization benchmark on `Qwen/Qwen1.5-MoE-A2.7B-Chat` (quantizing routed experts to 2-bit/4-bit while keeping shared experts, attention, and router at INT8/BF16, compared against uniform quantization and ablations).

## 1. Scope & Files to Create

Create the following structure:
- `pyproject.toml`: Python >= 3.11, `src` layout (`int8_selective_moe`), optional `dev` (`pytest>=8.0`) and `modal` (`modal>=0.73`). Keep local CPU dependencies lightweight (`numpy` optional or `torch` if installed in local env; make sure CPU tests run cleanly with `uv run --extra dev pytest -v`). Check whether local Python has `torch` installed or add `torch` to dependencies so `uv run --extra dev pytest -v` works out of the box on macOS CPU.
- `src/int8_selective_moe/__init__.py`
- `src/int8_selective_moe/int8_linear.py`:
  - `quantize_weights_int8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]`: per-output-channel symmetric INT8 quantization (`W_q` int8 `[N, K]`, `W_s` float32 `[N]`), guarding against zero rows (`clamp(min=1e-8)`).
  - `quantize_activations_per_row_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]`: pure PyTorch per-row symmetric INT8 quantization (`X_q` int8 `[M, K]`, `X_s` float32 `[M]`).
  - `int8_linear_ref(x: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor`: exact PyTorch CPU/CUDA reference returning FP16 for FP16 inputs, FP32 for CPU FP32 inputs, and BF16 otherwise.
  - `DynamicInt8Linear(nn.Module)`: drop-in replacement for `nn.Linear` with `from_linear(cls, linear: nn.Linear)`. Stores `w_q` (int8), `w_s` (float32), optional `bias`. On CUDA when Triton is available, calls `triton_dynamic_int8_linear(x, self.w_q, self.w_s, self.bias)`; on CPU or fallback, calls `int8_linear_ref`. Handles arbitrary leading batch dimensions `(*, K) -> (*, N)`.
- `src/int8_selective_moe/triton_int8_kernel.py`:
  - Guard `import triton` so importing on macOS CPU does not crash (expose `HAS_TRITON = True/False`).
  - Triton kernel `_quantize_rowwise_int8_kernel` + wrapper `quantize_activations_per_row_triton(x: torch.Tensor)`: computes row-wise `max(abs(x)) / 127.0` and writes `x_q` (int8) and `x_s` (fp32). Handle arbitrary `K` (including non-power-of-two `K` via masked loop or next_power_of_2 block).
  - Triton autotuned W8A8 matmul kernel `_int8_matmul_dequant_kernel` + wrapper `triton_int8_matmul(x_q, w_q, x_s, w_s, bias=None)`:
    - Takes `x_q` `[M, K]` int8, `w_q` `[N, K]` int8 (pass strides so `W^T` is read without copying or pre-transpose as `[K, N]` contiguous—whichever is fastest for Triton Tensor Cores; document layout clearly!).
    - Accumulates `tl.dot(a, b, acc)` in `tl.int32` (`out_dtype=tl.int32`).
    - Epilogue multiplies `acc.to(tl.float32) * x_s[:, None] * w_s[None, :]`, adds optional `bias[None, :]`, stores directly in the output dtype (FP16 for FP16 inputs, BF16 otherwise).
    - Autotune configs covering small `M` (decode) and large `M` (prefill), using `GROUP_SIZE_M = 8` L2 swizzling.
  - `triton_dynamic_int8_linear(x, w_q, w_s, bias=None)`: reshapes `(*, K)` to `(M, K)`, runs `quantize_activations_per_row_triton`, runs `triton_int8_matmul`, reshapes to `(*, N)`.
- `src/int8_selective_moe/selective_moe.py`:
  - `classify_moe_module(name: str) -> str`: classifies module names into `"routed_expert"`, `"shared_expert"`, `"router"`, `"attention"`, `"other"`. Must accurately handle `Qwen/Qwen1.5-MoE-A2.7B-Chat` (`model.layers.0.mlp.experts.0.gate_proj`, `model.layers.0.mlp.shared_expert.gate_proj`, `model.layers.0.mlp.shared_expert_gate`, `model.layers.0.mlp.gate`, `model.layers.0.self_attn.q_proj`, `lm_head`) as well as DeepSeek-MoE / Mixtral / OLMoE naming patterns.
  - `quantize_groupwise_asym(weight: torch.Tensor, bits: int, group_size: int = 64, mse_opt: bool = True) -> dict`:
    - Asymmetric per-group quantization for `bits in {2, 3, 4}`.
    - Pads `K` if not divisible by `group_size`.
    - When `mse_opt=True` and `bits <= 3`, runs a fast vectorized clip-ratio grid search (e.g. 9 ratios from 0.60 to 1.00) per group to minimize squared reconstruction error, matching the quality of IQ2/Q2_K style quantization instead of naive min-max.
    - Returns packed/uint8 quantized codes (`qweight`), `scales` (fp16), `zeros` (fp16), `orig_shape`, `bits`, `group_size`.
    - `dequantize_groupwise_asym(qstate: dict, dtype=torch.bfloat16) -> torch.Tensor`.
  - `GroupwiseQuantLinear(nn.Module)`: drop-in replacement for `nn.Linear` storing compressed groupwise quantized weights (`bits in {2, 3, 4}`, `group_size=64`), dequantizing on the fly in `forward` (or caching unpacked only during forward, keeping weights compressed in VRAM so VRAM footprint actually drops!), and exposing `weight_bytes()` (exact packed byte count: `numel * bits / 8 + scales_bytes + zeros_bytes`).
  - `PRESETS`: dictionary defining 7 schemes:
    1. `bf16`: all bf16
    2. `uniform_w8a8`: all linear layers -> `int8` (`DynamicInt8Linear`)
    3. `uniform_w4`: all linear layers -> `w4` (`GroupwiseQuantLinear(bits=4)`)
    4. `uniform_w2`: all linear layers -> `w2` (`GroupwiseQuantLinear(bits=2)`)
    5. `selective_w4_int8`: `routed_expert` -> `w4`, `shared_expert` & `attention` -> `int8`, `router` -> `bf16`
    6. `selective_w2_int8`: `routed_expert` -> `w2`, `shared_expert` & `attention` -> `int8`, `router` -> `bf16`
    7. `selective_w2_quant_router_shared`: `routed_expert`, `shared_expert`, `router` -> `w2`, `attention` -> `int8`
    (Keep `lm_head` / `"other"` in BF16 across all schemes, and document this clearly.)
  - `apply_moe_quantization(model: nn.Module, scheme: str, group_size: int = 64) -> dict`: replaces matching `nn.Linear` modules in-place and returns a stats dict with counts per role, effective average bits per parameter (across all transformer linear weights), and total packed weight GB vs BF16 GB.
- `src/int8_selective_moe/bench_int8.py`:
  - Runs Track A benchmark on CUDA across realistic LLM/MoE shapes:
    `(16, 4096, 4096)`, `(64, 4096, 4096)`, `(512, 4096, 4096)`, `(2048, 2048, 2048)`, `(2048, 4096, 4096)`, `(2048, 4096, 14336)`, `(4096, 4096, 4096)`, `(4096, 2048, 5632)`.
  - Compares: `bf16_cublas` (`F.linear`), `triton_dyn_int8` (`DynamicInt8Linear`), and `torch_int_mm` (PyTorch `torch._int_mm` + dynamic per-row quant).
  - Uses CUDA events / `triton.testing.do_bench` for accurate GPU timing (warmup=25, rep=100).
  - Computes accuracy metrics vs BF16 reference (`max_abs_err`, `rel_l2_err`, `cosine_sim`), speedup vs BF16, and effective TFLOPS (`2*M*N*K / time_s / 1e12`).
  - Saves structured JSON result.
- `src/int8_selective_moe/bench_moe.py`:
  - Runs Track B benchmark on `Qwen/Qwen1.5-MoE-A2.7B-Chat` on CUDA.
  - Evaluates each requested scheme on:
    - WikiText-2 test perplexity (`wikitext`, `wikitext-2-raw-v1`, `test` split, 32 non-overlapping chunks of 512 tokens = 16,384 tokens; `--smoke` uses 4 chunks).
    - Forward-pass throughput (tok/s on eval chunks) and peak allocated VRAM (GB).
    - 3 short deterministic greedy generation probes (math, code, factual) saved in JSON so coherence vs collapse is directly observable.
    - Effective bits per param and packed linear weight size (GB).
  - Frees GPU memory (`del model; gc.collect(); torch.cuda.empty_cache()`) cleanly between schemes, reloading from local HF cache.
- `src/int8_selective_moe/report.py`:
  - CLI `python -m int8_selective_moe.report results/` that reads `int8_bench_*.json` and `moe_selective_*.json` and prints clean markdown tables.
- `modal_app.py`:
  - Modal L40S (`gpu="L40S"`, `$1.99/hr`, timeout=3600) with persistent HF volume `int8-selective-moe-hf-cache`.
  - Image: `nvidia/cuda:12.4.1-devel-ubuntu22.04` (or `debian_slim` with `torch>=2.5.1`, `triton>=3.1.0`, `transformers>=4.46`, `datasets>=3.0`, `accelerate>=1.0`).
  - Local entrypoint supporting:
    - `--mode int8` -> runs Track A, writes `results/int8_bench_l40s.json`
    - `--mode moe [--schemes ...] [--smoke]` -> runs Track B, writes `results/moe_selective_l40s.json`
- `tests/test_int8_and_moe.py`:
  - Comprehensive CPU unit tests:
    1. `quantize_weights_int8` & `quantize_activations_per_row_ref` shape, dtype, zero-row safety, and reconstruction error bounds.
    2. `DynamicInt8Linear.from_linear` matches `nn.Linear` within expected INT8 tolerance (cosine sim > 0.999, rel L2 < 0.02) on both 2D `(M, K)` and 3D `(B, T, K)` inputs with and without bias.
    3. `classify_moe_module` correctly classifies Qwen1.5-MoE, DeepSeek-MoE, and Mixtral layer names.
    4. `quantize_groupwise_asym` / `dequantize_groupwise_asym` for 2-bit, 3-bit, and 4-bit (including non-multiple-of-64 K), verifying that `mse_opt=True` has <= MSE of `mse_opt=False` at 2-bit.
    5. `apply_moe_quantization` on a tiny synthetic MoE `nn.Module` (with attention, router, shared_expert, and 4 routed experts) across all 7 presets: verifies module types, effective bits ordering (`bf16 > uniform_w8a8 > uniform_w4 > selective_w4_int8 > selective_w2_int8 > uniform_w2` when routed experts dominate), and forward pass runs without NaN.
    6. `report.py` formats synthetic Track A and Track B JSON files without error.
- `README.md`: concise overview, architecture, and exact reproduce commands (`uv run --extra dev pytest -v`, `PYTHONPATH=src modal-pick run modal_app.py --mode int8`, `PYTHONPATH=src modal-pick run modal_app.py --mode moe`).

## 2. Done Criteria

1. `uv run --extra dev pytest -v` passes all unit tests cleanly on local CPU.
2. `python3 -m py_compile modal_app.py src/int8_selective_moe/*.py` succeeds with exit code 0.
3. No hardcoded secrets, no Co-Authored-By trailers.

## 3. Break Test

For `tests/test_int8_and_moe.py`, temporarily break one assertion target (e.g., flip a sign or return wrong role in `classify_moe_module`), confirm `uv run --extra dev pytest -v` fails, then revert the break and re-run `uv run --extra dev pytest -v` to confirm green.

Do not stop to ask for approval. Deliver the finished files.
