# Sprint Contract: Grouped-BF16 Baseline, KV-Cache Decode Benchmark & Plots

Extend `/Users/sunhwang/int8-selective-moe` with:
1. A **Grouped-BF16 Triton MoE baseline** (`GroupedBF16MoEBlock`) so our 5x grouped W4/W2 speedup is isolated against both stock HF sequential BF16 AND grouped BF16 Triton (separating launch-overhead reduction from memory-bandwidth quantization speedup).
2. A **true autoregressive decode benchmark with KV cache** (`bench_decode.py`, Modal `--mode decode`, saving `results/moe_decode_l40s.json`) measuring prefill (512-tok chunk) and autoregressive decode (`use_cache=True`, 128-token prompt -> 64 generated tokens at `batch=1, 8, 32`) across 4 arms on `Qwen/Qwen1.5-MoE-A2.7B-Chat`:
   - `bf16_seq` (stock HF 60-expert sequential loop)
   - `bf16_grouped` (grouped BF16 Triton MoE — 48 launches total, zero quantization)
   - `selective_w4_int8` (grouped W4A16 Triton MoE + dynamic INT8 attention/shared + BF16 router)
   - `selective_w2_int8` (grouped W2A16 Triton MoE + dynamic INT8 attention/shared + BF16 router)
3. A **2-panel publication-quality Matplotlib plotting script** (`scripts/plot_results.py`, saving `results/selective_moe_l40s.png`) that reads `results/moe_selective_l40s.json`, `results/moe_grouped_l40s.json`, and `results/moe_decode_l40s.json` (gracefully handling missing decode JSON if run before GPU bench).

## 1. Grouped-BF16 Triton Kernel (`src/int8_selective_moe/triton_grouped_moe.py`)

- Add `_grouped_bf16_moe_kernel` + `grouped_bf16_moe_linear(...)`:
  - Same `build_moe_tile_map`, `DIV_TOP_K`, `MUL_WEIGHT`, `NUM_TILES_PTR`, `BM`, `BN=64`, `BK=64` structure as `_grouped_lowbit_moe_kernel`, except `W` is `[E, K, N]` `bfloat16` (no bit unpacking or scale/zero loads).
- Add `GroupedBF16MoEBlock(nn.Module)`:
  - `from_qwen2_moe_block(moe_block)`: stacks all `E` experts' `gate_proj` + `up_proj` weights as `gate_up_w` `[E, H, 2*I]` `bf16` and `down_proj` as `down_w` `[E, I, H]` `bf16`. Preserves `self.gate`, `self.shared_expert`, `self.shared_expert_gate`.
  - `weight_bytes()` returns exact BF16 byte count of stacked expert weights.
  - `forward(hidden_states)`: uses `_grouped_bf16_moe_kernel` on CUDA+Triton, and an exact PyTorch reference on CPU (for unit tests!). Returns `(final_hidden_states, router_logits)`.
- In `src/int8_selective_moe/selective_moe.py`:
  - When `apply_moe_quantization(model, "bf16", grouped_moe=True)` is called, replace each MoE block with `GroupedBF16MoEBlock` (so `bf16` with `grouped_moe=True` benchmarks grouped BF16 Triton!). Keep `grouped_moe=False` untouched as stock HF sequential BF16.

## 2. True Autoregressive Decode Benchmark (`src/int8_selective_moe/bench_decode.py` & `modal_app.py`)

- Create `src/int8_selective_moe/bench_decode.py`:
  - Arms: `("bf16_seq", "bf16_grouped", "selective_w4_int8", "selective_w2_int8")` (CLI `--arms` filter + `--batches 1 8 32` + `--prompt-len 128` + `--decode-steps 64` + `--smoke` flag using `batches=[1, 8], decode_steps=8`).
  - For each arm:
    - Load `Qwen/Qwen1.5-MoE-A2.7B-Chat` in BF16 on CUDA (`local_files_only=i > 0`).
    - Apply quantization:
      - `bf16_seq`: `apply_moe_quantization(model, "bf16", grouped_moe=False)`
      - `bf16_grouped`: `apply_moe_quantization(model, "bf16", grouped_moe=True)`
      - `selective_w4_int8`: `apply_moe_quantization(model, "selective_w4_int8", grouped_moe=True)`
      - `selective_w2_int8`: `apply_moe_quantization(model, "selective_w2_int8", grouped_moe=True)`
    - For each batch size `B` in `batches`:
      - Build deterministic `input_ids` of shape `(B, prompt_len)` on CUDA.
      - Warmup: 1 prefill + 4 decode steps with `use_cache=True`.
      - Synchronize and reset peak memory stats.
      - Measure **prefill latency** (`start/end` CUDA events around `out = model(input_ids=input_ids, use_cache=True)` -> `past_key_values = out.past_key_values`, `next_tok = out.logits[:, -1:].argmax(-1)`).
      - Measure **decode loop** (`decode_steps` greedy steps with `model(input_ids=next_tok, past_key_values=past_key_values, use_cache=True)`, timing the entire decode loop with CUDA events).
      - Record `prefill_tok_per_sec = B * prompt_len / prefill_s`, `decode_tok_per_sec = B * decode_steps / decode_s`, `ms_per_step = decode_s * 1000 / decode_steps`, `peak_vram_gb`.
    - Clean up model + `gc.collect()` + `torch.cuda.empty_cache()` between arms.
  - Write JSON to `--output` (`results/moe_decode_l40s.json`).
- Wire `--mode decode` into `modal_app.py` (supports `--schemes` / `--smoke` or `--arms` via `--schemes`, writes `results/moe_decode_l40s.json`) and add Track D table to `src/int8_selective_moe/report.py`.

## 3. Plotting Script (`scripts/plot_results.py`)

- Add `matplotlib>=3.9` to `dev` optional dependencies in `pyproject.toml` (keep core dependencies lightweight).
- Create `scripts/plot_results.py`:
  - Reads `results/moe_selective_l40s.json`, `results/moe_grouped_l40s.json`, and optionally `results/moe_decode_l40s.json`.
  - Produces a clean, high-DPI (180 dpi) 2-panel figure `results/selective_moe_l40s.png`:
    - **Left panel**: Peak VRAM (GB) vs WikiText-2 Perplexity (log-y scale so both `selective_w2_int8` at 15.98 and collapsed `uniform_w2` at 1661.53 / `quant_router_shared` at 3331.64 are clearly visible with clean non-overlapping labels and an annotation highlighting the 104x PPL rescue from protecting shared experts + router).
    - **Right panel**: Throughput progression bar chart (or grouped bar chart showing prefill + decode `batch=1, 8, 32` if `moe_decode_l40s.json` exists, else Unfused -> Per-Expert -> Grouped prefill tok/s vs BF16).
  - Runs cleanly with `uv run --extra dev python scripts/plot_results.py`.

## 4. Tests & Done Criteria

- Add unit tests in `tests/test_int8_and_moe.py`:
  - `GroupedBF16MoEBlock` CPU parity vs sequential BF16 `Qwen2MoeSparseMoeBlock` (and CUDA-guarded Triton parity test).
  - `apply_moe_quantization(model, "bf16", grouped_moe=True)` replaces MoE blocks with `GroupedBF16MoEBlock` and preserves `effective_bits == 16.0`.
  - `report.py` renders synthetic `moe_decode_*.json`.
- Run `uv run --extra dev pytest -v`, `python3 -m py_compile modal_app.py scripts/plot_results.py src/int8_selective_moe/*.py`, and `uv run --extra dev python scripts/plot_results.py` to confirm green.

Do not stop to ask for approval. Deliver the finished files.
