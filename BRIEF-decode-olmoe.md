# Sprint Contract: Decode-Fast Selective BF16 Preset & Cross-Model OLMoE Validation

Extend `/Users/sunhwang/int8-selective-moe` with two additions:

## 1. Decode-fast selective BF16 presets (`selective_w4_bf16` & `selective_w2_bf16`)

Why: In Track D (`moe_decode_l40s.json`), `selective_w4_int8` beat `bf16_grouped` at `batch=32` decode (`918.3` vs `670.5 tok/s`) and on all prefill batches, but lost at `batch=1` (`28.4` vs `43.4 tok/s`) because `DynamicInt8Linear` runs 2 Triton kernels on attention + shared experts even when `M=1`. Keeping attention + shared experts + router in BF16 (only ~10% of MoE weights, ~1.3 GB extra VRAM) while quantizing the 60 routed experts to grouped W4/W2 lets cuBLAS run attention/shared at ~15 us while grouped W4/W2 cuts expert HBM traffic 4x-8x!

- In `src/int8_selective_moe/selective_moe.py`:
  - Add two presets to `PRESETS`:
    - `"selective_w4_bf16": {"routed_expert": "w4"}` (routed experts W4, shared + attention + router BF16)
    - `"selective_w2_bf16": {"routed_expert": "w2"}` (routed experts W2, shared + attention + router BF16)
- In `src/int8_selective_moe/bench_decode.py`:
  - Add `"selective_w4_bf16"` and `"selective_w2_bf16"` to `ARMS` and `ARM_SCHEME` (both with `grouped=True`), so `--mode decode` benchmarks all 6 arms:
    `("bf16_seq", "bf16_grouped", "selective_w4_int8", "selective_w2_int8", "selective_w4_bf16", "selective_w2_bf16")`.

## 2. Cross-Model MoE Support (`allenai/OLMoE-1B-7B-0924-Instruct`)

Why: Prove that selective 2-bit / 4-bit MoE quantization (rescuing 2-bit collapse by protecting attention and the router) generalizes beyond `Qwen/Qwen1.5-MoE-A2.7B-Chat` to a completely different open-weights MoE architecture (`allenai/OLMoE-1B-7B-0924-Instruct`: 6.9B params, 16 layers, 64 routed experts per layer, top-8 routing, native in `transformers==4.51.3`, no shared experts).

- In `src/int8_selective_moe/selective_moe.py` & `triton_grouped_moe.py`:
  - Verify `classify_moe_module` handles OLMoE module names (`model.layers.0.mlp.experts.0.gate_proj`, `model.layers.0.mlp.gate`, `model.layers.0.self_attn.q_proj`) — already matches, add explicit OLMoE test cases in `tests/test_int8_and_moe.py`!
  - Make `GroupedQuantMoEBlock.from_qwen2_moe_block` (and `apply_moe_quantization`) gracefully handle MoE blocks WITHOUT `shared_expert` / `shared_expert_gate` (like OLMoE `OlmoeSparseMoeBlock`, which has `.gate`, `.experts`, `.top_k`, `.norm_topk_prob` — or `hasattr(moe_block, "shared_expert")` check). When `shared_expert` is None, skip the shared expert addition in `forward()`.
- In `src/int8_selective_moe/bench_moe.py`:
  - Add `--model` CLI flag defaulting to `Qwen/Qwen1.5-MoE-A2.7B-Chat`.
  - When `tokenizer.chat_template` is missing (in case a base model is ever passed), fall back cleanly to raw prompt text in `_generate_probes`.
- In `modal_app.py`:
  - Add `model: str = ""` parameter to `main()` and `benchmark()`.
  - When `--mode moe --model allenai/OLMoE-1B-7B-0924-Instruct` is passed, forward `--model` to `bench_moe` and write to `results/moe_olmoe_l40s.json` (or derive a clean slug from model name if non-default, e.g. `moe_olmoe_l40s.json` when `"olmoe"` in model.lower(), so existing `moe_selective_l40s.json` is never overwritten!).
- In `src/int8_selective_moe/report.py`:
  - Render any `moe_olmoe_*.json` (or `moe_*.json` generally) cleanly.

## 3. Update `scripts/plot_results.py`

- Make sure `_right_decode` handles 6 arms cleanly (adjust bar width to `0.13` and palette with 6 distinct colors) so `selective_w4_bf16` and `selective_w2_bf16` display cleanly alongside `bf16_seq`, `bf16_grouped`, `selective_w4_int8`, and `selective_w2_int8`.

## 4. Tests & Done Criteria

- Add unit tests in `tests/test_int8_and_moe.py` for:
  - `selective_w4_bf16` and `selective_w2_bf16` presets
  - `GroupedQuantMoEBlock` on a no-shared-expert OLMoE-shaped block (verifying forward parity and no `AttributeError` when `shared_expert` is absent).
- Run `uv run --extra dev pytest -v` and `python3 -m py_compile modal_app.py scripts/plot_results.py src/int8_selective_moe/*.py`.

Do not stop to ask for approval. Deliver the finished files.
