# Sprint Contract: Grouped-MoE W4A16/W2A16 Triton Kernel

Implement a fused Grouped-MoE W4A16/W2A16 Triton kernel and wire it into `selective_moe.py` to eliminate the 60-expert sequential Python loop in `Qwen/Qwen1.5-MoE-A2.7B-Chat`.

## 1. Create `src/int8_selective_moe/triton_grouped_moe.py`

- Guard `import triton` with `HAS_TRITON = True/False` so macOS CPU imports work cleanly.
- Implement `build_moe_tile_map(flat_expert_ids: torch.Tensor, num_experts: int, block_m: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]`:
  - Pure PyTorch (works on CPU and CUDA, no Python loops over experts, zero CPU-GPU sync required using fixed upper bound `max_tiles = (m_total + block_m - 1) // block_m + num_experts`).
  - Sorts `flat_expert_ids` (`sorted_experts, perm = torch.sort(flat_expert_ids)`), computes per-expert counts and padded tile offsets (multiples of `block_m`), and returns:
    - `tile_expert_ids`: `[max_tiles]` int32 (expert index owning each M-tile)
    - `tile_token_ids`: `[max_tiles * block_m]` int32 (original flat token index `perm[i]` in `[0, m_total)`, or `-1` for padded slots)
    - `num_tiles`: 1-element int32 tensor holding actual active tile count.
  - Handle any `m_total >= 1` (including decode `m_total = 4` and prefill `m_total = 2048`) and experts with 0 routed tokens cleanly.
- Implement Triton kernel `_grouped_lowbit_moe_kernel`:
  - Inputs: `X` `[N_x, K]` bf16, `QW` `[E, K_words, N]` int32 (contiguous), `SCALES` `[E, num_groups, N]` fp16, `ZEROS` `[E, num_groups, N]` fp16, `TILE_EXPERT_IDS`, `TILE_TOKEN_IDS`, `NUM_TILES_PTR`, `ROUTING_WEIGHTS` (optional `[M_total]` fp32/bf16), `Y` `[M_total, N]` bf16.
  - `DIV_TOP_K: tl.constexpr`: if True, reads `X[tok_ids // TOP_K, k]` so `gate_up_proj` needs no input gather; if False, reads `X[tok_ids, k]` for `down_proj`.
  - `MUL_WEIGHT: tl.constexpr`: if True, multiplies `acc` by `ROUTING_WEIGHTS[tok_ids]` in fp32 before storing bf16 `Y`.
  - Grid: `(max_tiles * tl.cdiv(N, BN),)` with `pid_m = pid // tiles_n` (or L2 swizzled), early-returning if `pid_m >= tl.load(NUM_TILES_PTR)`.
  - Keep `BM` fixed between `build_moe_tile_map` and the kernel (`BM=16` for `m_total <= 256` and `BM=32` for `m_total > 256`, or `BM=16` always so decode wastes minimal padding), `BN=64` or `128`, `BK=64` (matching `group_size=64`).
  - Unpacks 2-bit or 4-bit codes from `QW[expert_id, word, n]` in registers using the exact same little-endian K-packing as `pack_int32_k` in `triton_lowbit_kernel.py`, multiplies by `SCALES[expert_id, group, n]` + `ZEROS[expert_id, group, n]`, casts to bf16, accumulates `tl.dot(a, b, acc, out_dtype=tl.float32)`.
  - Stores `Y[tok_ids, n]` masked by `(tok_ids >= 0) & (tok_ids < M_total) & (n < N)`.
- Implement `GroupedQuantMoEBlock(nn.Module)`:
  - Built via `from_qwen2_moe_block(moe_block, bits: int, group_size: int = 64)` (accepts any `nn.Module` with `.gate`, `.experts` list of `gate_proj`/`up_proj`/`down_proj`, `.shared_expert`, `.shared_expert_gate`, `.top_k`, `.norm_topk_prob`).
  - Quantizes all `E` experts' `gate_proj` and `up_proj` weights and fuses them along `N` into one stacked `gate_up_qw` `[E, K_words, 2 * I]` (plus `gate_up_scales`, `gate_up_zeros`), and stacks `down_proj` into `down_qw` `[E, I_words, H]` (plus `down_scales`, `down_zeros`).
  - Preserves `self.gate`, `self.shared_expert`, `self.shared_expert_gate` as child modules so `apply_moe_quantization` still quantizes `shared_expert` (e.g. `DynamicInt8Linear`) and keeps `gate`/`shared_expert_gate` per preset!
  - Exposes `weight_bytes()` returning exact packed bytes of all stacked expert buffers.
  - `forward(hidden_states)`: runs `self.gate(hidden_states)`, softmax + topk + optional `norm_topk_prob`; on CUDA with `HAS_TRITON` and `bits in (2, 4)`, runs:
    1. `build_moe_tile_map`
    2. grouped `gate_up` Triton kernel -> `F.silu(gate) * up`
    3. grouped `down` Triton kernel with `MUL_WEIGHT=True` -> `.view(n_tok, top_k, hidden).sum(dim=1)`
    On CPU (for unit tests), runs an exact PyTorch reference using `unpack_int32_k` and the same stacked buffers so CPU tests verify end-to-end parity!
  - Adds `F.sigmoid(self.shared_expert_gate(hidden_states)) * self.shared_expert(hidden_states)` and returns `(final_hidden_states, router_logits)` matching HF `Qwen2MoeSparseMoeBlock.forward` return signature in `transformers==4.51.3`.

## 2. Wire into `selective_moe.py`, `bench_moe.py`, `modal_app.py`, `report.py`

- Add `grouped_moe: bool = False` to `apply_moe_quantization(model, scheme, group_size=64, grouped_moe=False)`:
  - When `grouped_moe=True` and the scheme quantizes `routed_expert` to `w2` or `w4`, replace each MoE block (modules with `.experts`, `.gate`, `.shared_expert`, `.shared_expert_gate`) with `GroupedQuantMoEBlock` while still quantizing `shared_expert` and `attention` per the preset and keeping `packed_weight_gb`, `effective_bits`, `counts_by_role`, and `replaced_by_role` accurate.
- Add `--grouped` CLI flag to `bench_moe.py` and `grouped: bool = False` to `modal_app.py` (when `--mode moe --grouped`, write `results/moe_grouped_l40s.json` so existing `moe_selective_l40s.json` and `moe_fused_l40s.json` are preserved).
- Update `report.py` to render `moe_grouped_*.json` if present.

## 3. Tests

Add unit tests in `tests/test_int8_and_moe.py`:
- Test `build_moe_tile_map` on edge cases (empty experts, decode M=4, prefill M=128, exact token coverage and no duplicates).
- Test `GroupedQuantMoEBlock` on a synthetic Qwen2-MoE-shaped block (CPU + CUDA-guarded Triton parity test) verifying exact output parity with sequential `GroupwiseQuantLinear` experts and exact `weight_bytes()`.
- Test `apply_moe_quantization(..., grouped_moe=True)` for `selective_w4_int8` and `selective_w2_int8`.

## 4. Done Criteria

1. `uv run --extra dev pytest -v` passes cleanly.
2. `python3 -m py_compile modal_app.py src/int8_selective_moe/*.py` exits 0.

Do not stop to ask for approval. Deliver the finished files.
