"""Grouped BF16/W4A16/W2A16 MoE: one tiled Triton launch instead of a per-expert loop."""

import torch
from torch import nn
from torch.nn import functional as F

from .triton_lowbit_kernel import HAS_TRITON, unpack_int32_k

if HAS_TRITON:
    import triton
    import triton.language as tl


def moe_block_m(m_total: int) -> int:
    return 16 if m_total <= 256 else 32


def build_moe_tile_map(
    flat_expert_ids: torch.Tensor, num_experts: int, block_m: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sort tokens by expert and emit padded M-tiles. Host never reads GPU counts."""
    m_total = flat_expert_ids.numel()
    device = flat_expert_ids.device
    max_tiles = (m_total + block_m - 1) // block_m + num_experts
    if m_total == 0:
        # Preserve padded capacity without indexing an empty permutation.
        return (
            torch.zeros(max_tiles, dtype=torch.int32, device=device),
            torch.full((max_tiles * block_m,), -1, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
        )
    _, perm = torch.sort(flat_expert_ids)
    counts = torch.bincount(flat_expert_ids.to(torch.int64), minlength=num_experts)
    tiles_e = (counts + block_m - 1) // block_m
    tile_off = torch.cumsum(tiles_e, 0) - tiles_e
    tok_off = torch.cumsum(counts, 0) - counts
    n_tiles = tiles_e.sum()
    tile = torch.arange(max_tiles, device=device)
    expert = torch.searchsorted(torch.cumsum(tiles_e, 0), tile, right=True).clamp(max=num_experts - 1)
    tile_expert_ids = torch.where(tile < n_tiles, expert, 0).to(torch.int32)
    slot = torch.arange(max_tiles * block_m, device=device)
    tile_i, lane = slot // block_m, slot % block_m
    e = expert[tile_i]
    sorted_i = tok_off[e] + (tile_i - tile_off[e]) * block_m + lane
    valid = (tile_i < n_tiles) & (sorted_i < tok_off[e] + counts[e])
    safe = sorted_i.clamp(0, m_total - 1)
    tile_token_ids = torch.where(valid, perm[safe], -1).to(torch.int32)
    return tile_expert_ids, tile_token_ids, n_tiles.to(torch.int32).reshape(1)


if HAS_TRITON:
    @triton.jit
    def _grouped_lowbit_moe_kernel(
        X, QW, SCALES, ZEROS, TILE_EXPERT_IDS, TILE_TOKEN_IDS, NUM_TILES_PTR, ROUTING_WEIGHTS, Y,
        M_TOTAL, N_X, N: tl.constexpr, K: tl.constexpr, K_PAD: tl.constexpr,
        stride_xm, stride_xk, stride_qe, stride_qw, stride_qn, stride_se, stride_sg, stride_sn,
        TOP_K: tl.constexpr, BITS: tl.constexpr, GROUP_SIZE: tl.constexpr,
        DIV_TOP_K: tl.constexpr, MUL_WEIGHT: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tiles_n = tl.cdiv(N, BN)
        pid_m = pid // tiles_n
        if pid_m >= tl.load(NUM_TILES_PTR):
            return
        n = (pid % tiles_n) * BN + tl.arange(0, BN)
        tok_ids = tl.load(TILE_TOKEN_IDS + pid_m * BM + tl.arange(0, BM))
        valid_tok = (tok_ids >= 0) & (tok_ids < M_TOTAL)
        safe_tok = tl.where(valid_tok, tok_ids, 0)
        rows = safe_tok // TOP_K if DIV_TOP_K else safe_tok
        expert_id = tl.load(TILE_EXPERT_IDS + pid_m)
        PACK: tl.constexpr = 32 // BITS
        rk, rw = tl.arange(0, BK), tl.arange(0, BK // PACK)
        shifts = tl.arange(0, PACK) * BITS
        acc = tl.full((BM, BN), 0, tl.float32)
        qw = QW + expert_id * stride_qe
        sc = SCALES + expert_id * stride_se
        zr = ZEROS + expert_id * stride_se
        for block in range(tl.cdiv(K, BK)):
            k = block * BK + rk
            a = tl.load(
                X + rows[:, None] * stride_xm + k[None, :] * stride_xk,
                valid_tok[:, None] & (rows[:, None] < N_X) & (k[None, :] < K), other=0,
            ).to(tl.bfloat16)
            word = block * (BK // PACK) + rw
            packed = tl.load(
                qw + word[:, None] * stride_qw + n[None, :] * stride_qn,
                (word[:, None] * PACK < K_PAD) & (n[None, :] < N), other=0,
            )
            q = tl.reshape((packed[:, None, :] >> shifts[None, :, None]) & ((1 << BITS) - 1), (BK, BN))
            group = block + tl.arange(0, 1) if GROUP_SIZE == BK else k // GROUP_SIZE
            offsets = group[:, None] * stride_sg + n[None, :] * stride_sn
            scale_ok = (group[:, None] < K_PAD // GROUP_SIZE) & (n[None, :] < N)
            scale = tl.load(sc + offsets, scale_ok, other=0).to(tl.float32)
            zero = tl.load(zr + offsets, scale_ok, other=0).to(tl.float32)
            b = (q.to(tl.float32) * scale + zero).to(tl.bfloat16)
            acc = tl.dot(a, b, acc, out_dtype=tl.float32)
        if MUL_WEIGHT:
            acc *= tl.load(ROUTING_WEIGHTS + safe_tok, valid_tok, other=0).to(tl.float32)[:, None]
        tl.store(
            Y + safe_tok[:, None] * N + n[None, :], acc.to(tl.bfloat16),
            valid_tok[:, None] & (n[None, :] < N),
        )


def grouped_lowbit_moe_linear(
    x: torch.Tensor, qw: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor,
    tile_expert_ids: torch.Tensor, tile_token_ids: torch.Tensor, num_tiles: torch.Tensor,
    m_total: int, k_orig: int, bits: int, group_size: int, top_k: int,
    div_top_k: bool, routing_weights: torch.Tensor | None = None, block_m: int = 16,
) -> torch.Tensor:
    if not HAS_TRITON or not x.is_cuda or x.dtype != torch.bfloat16:
        raise RuntimeError("Grouped MoE Triton linear requires CUDA BF16 activations and Triton")
    n = qw.shape[-1]
    y = x.new_empty((m_total, n))
    if m_total and n:
        x = x.contiguous()
        qw, scales, zeros = qw.contiguous(), scales.contiguous(), zeros.contiguous()
        weights = y if routing_weights is None else routing_weights.contiguous()
        bn, bk = 64, 64
        grid = (tile_expert_ids.shape[0] * triton.cdiv(n, bn),)
        with torch.cuda.device(x.device):
            _grouped_lowbit_moe_kernel[grid](
                x, qw, scales, zeros, tile_expert_ids, tile_token_ids, num_tiles, weights, y,
                m_total, x.shape[0], n, k_orig, scales.shape[-2] * group_size,
                *x.stride(), *qw.stride(), *scales.stride(),
                top_k, bits, group_size, div_top_k, routing_weights is not None,
                block_m, bn, bk, num_warps=4, num_stages=3,
            )
    return y


def _ref_grouped_linear(
    x: torch.Tensor, qw: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor,
    expert_ids: torch.Tensor, x_index: torch.Tensor, bits: int, group_size: int, k_orig: int,
) -> torch.Tensor:
    from .selective_moe import _dequantize_groupwise_codes

    n = qw.shape[-1]
    k_pad = scales.shape[-2] * group_size
    y = x.new_empty((expert_ids.numel(), n))
    for expert in range(qw.shape[0]):
        sel = expert_ids == expert
        if not bool(sel.any()):
            continue
        codes = unpack_int32_k(qw[expert], k_pad, bits)
        weight = _dequantize_groupwise_codes(
            codes, scales[expert].t(), zeros[expert].t(), n, k_orig, group_size, x.dtype,
        )
        y[sel] = F.linear(x[x_index[sel]], weight)
    return y


class GroupedQuantMoEBlock(nn.Module):
    @classmethod
    @torch.no_grad()
    def from_qwen2_moe_block(
        cls, moe_block: nn.Module, bits: int, group_size: int = 64,
    ) -> "GroupedQuantMoEBlock":
        from .selective_moe import GroupwiseQuantLinear

        if bits not in (2, 4):
            raise ValueError("grouped MoE supports 2-bit or 4-bit experts")
        block = cls()
        block.gate = moe_block.gate
        block.shared_expert = getattr(moe_block, "shared_expert", None)
        block.shared_expert_gate = getattr(moe_block, "shared_expert_gate", None)
        block.top_k = moe_block.top_k
        block.norm_topk_prob = bool(getattr(moe_block, "norm_topk_prob", False))
        block.bits, block.group_size = bits, group_size
        block.num_experts = len(moe_block.experts)
        gate_up_qw, gate_up_s, gate_up_z, down_qw, down_s, down_z = [], [], [], [], [], []
        hidden = intermediate = None
        for expert in moe_block.experts:
            gate = GroupwiseQuantLinear.from_linear(expert.gate_proj, bits, group_size)
            up = GroupwiseQuantLinear.from_linear(expert.up_proj, bits, group_size)
            down = GroupwiseQuantLinear.from_linear(expert.down_proj, bits, group_size)
            hidden, intermediate = gate.in_features, gate.out_features
            gate_up_qw.append(torch.cat((gate.qweight, up.qweight), 1))
            gate_up_s.append(torch.cat((gate.scales, up.scales), 1))
            gate_up_z.append(torch.cat((gate.zeros, up.zeros), 1))
            down_qw.append(down.qweight)
            down_s.append(down.scales)
            down_z.append(down.zeros)
        block.hidden_size, block.intermediate_size = hidden, intermediate
        for name, parts in (
            ("gate_up_qw", gate_up_qw), ("gate_up_scales", gate_up_s), ("gate_up_zeros", gate_up_z),
            ("down_qw", down_qw), ("down_scales", down_s), ("down_zeros", down_z),
        ):
            block.register_buffer(name, torch.stack(parts).contiguous())
        return block.train(moe_block.training)

    def weight_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (
                self.gate_up_qw, self.gate_up_scales, self.gate_up_zeros,
                self.down_qw, self.down_scales, self.down_zeros,
            )
        )

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shape = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, shape[-1])
        n_tok = hidden_states.shape[0]
        router_logits = self.gate(hidden_states)
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected = torch.topk(routing_weights, self.top_k, dim=-1)
        if self.norm_topk_prob:
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(hidden_states.dtype)
        flat_ids = selected.reshape(-1)
        flat_w = routing_weights.reshape(-1)
        m_total = flat_ids.numel()
        use_triton = HAS_TRITON and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
        if use_triton:
            bm = moe_block_m(m_total)
            tiles = build_moe_tile_map(flat_ids, self.num_experts, bm)
            gate_up = grouped_lowbit_moe_linear(
                hidden_states, self.gate_up_qw, self.gate_up_scales, self.gate_up_zeros,
                *tiles, m_total, self.hidden_size, self.bits, self.group_size, self.top_k,
                True, block_m=bm,
            )
            hidden = F.silu(gate_up[:, :self.intermediate_size]) * gate_up[:, self.intermediate_size:]
            routed = grouped_lowbit_moe_linear(
                hidden, self.down_qw, self.down_scales, self.down_zeros,
                *tiles, m_total, self.intermediate_size, self.bits, self.group_size, self.top_k,
                False, flat_w, bm,
            )
        else:
            tok = torch.arange(n_tok, device=hidden_states.device).repeat_interleave(self.top_k)
            gate_up = _ref_grouped_linear(
                hidden_states, self.gate_up_qw, self.gate_up_scales, self.gate_up_zeros,
                flat_ids, tok, self.bits, self.group_size, self.hidden_size,
            )
            hidden = F.silu(gate_up[:, :self.intermediate_size]) * gate_up[:, self.intermediate_size:]
            routed = _ref_grouped_linear(
                hidden, self.down_qw, self.down_scales, self.down_zeros,
                flat_ids, torch.arange(m_total, device=hidden_states.device),
                self.bits, self.group_size, self.intermediate_size,
            )
            routed = routed * flat_w[:, None]
        final = routed.view(n_tok, self.top_k, self.hidden_size).sum(1)
        if self.shared_expert is not None:
            final = final + F.sigmoid(self.shared_expert_gate(hidden_states)) * self.shared_expert(hidden_states)
        return final.reshape(shape), router_logits


if HAS_TRITON:
    @triton.jit
    def _grouped_bf16_moe_kernel(
        X, W, TILE_EXPERT_IDS, TILE_TOKEN_IDS, NUM_TILES_PTR, ROUTING_WEIGHTS, Y,
        M_TOTAL, N_X, N: tl.constexpr, K: tl.constexpr,
        stride_xm, stride_xk, stride_we, stride_wk, stride_wn,
        TOP_K: tl.constexpr, DIV_TOP_K: tl.constexpr, MUL_WEIGHT: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tiles_n = tl.cdiv(N, BN)
        pid_m = pid // tiles_n
        if pid_m >= tl.load(NUM_TILES_PTR):
            return
        n = (pid % tiles_n) * BN + tl.arange(0, BN)
        tok_ids = tl.load(TILE_TOKEN_IDS + pid_m * BM + tl.arange(0, BM))
        valid_tok = (tok_ids >= 0) & (tok_ids < M_TOTAL)
        safe_tok = tl.where(valid_tok, tok_ids, 0)
        rows = safe_tok // TOP_K if DIV_TOP_K else safe_tok
        expert_id = tl.load(TILE_EXPERT_IDS + pid_m)
        rk = tl.arange(0, BK)
        acc = tl.full((BM, BN), 0, tl.float32)
        w = W + expert_id * stride_we
        for block in range(tl.cdiv(K, BK)):
            k = block * BK + rk
            a = tl.load(
                X + rows[:, None] * stride_xm + k[None, :] * stride_xk,
                valid_tok[:, None] & (rows[:, None] < N_X) & (k[None, :] < K), other=0,
            ).to(tl.bfloat16)
            b = tl.load(
                w + k[:, None] * stride_wk + n[None, :] * stride_wn,
                (k[:, None] < K) & (n[None, :] < N), other=0,
            ).to(tl.bfloat16)
            acc = tl.dot(a, b, acc, out_dtype=tl.float32)
        if MUL_WEIGHT:
            acc *= tl.load(ROUTING_WEIGHTS + safe_tok, valid_tok, other=0).to(tl.float32)[:, None]
        tl.store(
            Y + safe_tok[:, None] * N + n[None, :], acc.to(tl.bfloat16),
            valid_tok[:, None] & (n[None, :] < N),
        )


def grouped_bf16_moe_linear(
    x: torch.Tensor, w: torch.Tensor,
    tile_expert_ids: torch.Tensor, tile_token_ids: torch.Tensor, num_tiles: torch.Tensor,
    m_total: int, top_k: int, div_top_k: bool,
    routing_weights: torch.Tensor | None = None, block_m: int = 16,
) -> torch.Tensor:
    if not HAS_TRITON or not x.is_cuda or x.dtype != torch.bfloat16:
        raise RuntimeError("Grouped BF16 MoE Triton linear requires CUDA BF16 activations and Triton")
    n = w.shape[-1]
    y = x.new_empty((m_total, n))
    if m_total and n:
        x, w = x.contiguous(), w.contiguous()
        weights = y if routing_weights is None else routing_weights.contiguous()
        bn, bk = 64, 64
        grid = (tile_expert_ids.shape[0] * triton.cdiv(n, bn),)
        with torch.cuda.device(x.device):
            _grouped_bf16_moe_kernel[grid](
                x, w, tile_expert_ids, tile_token_ids, num_tiles, weights, y,
                m_total, x.shape[0], n, w.shape[-2],
                *x.stride(), *w.stride(),
                top_k, div_top_k, routing_weights is not None,
                block_m, bn, bk, num_warps=4, num_stages=3,
            )
    return y


def _ref_grouped_bf16_linear(
    x: torch.Tensor, w: torch.Tensor, expert_ids: torch.Tensor, x_index: torch.Tensor,
) -> torch.Tensor:
    y = x.new_empty((expert_ids.numel(), w.shape[-1]))
    for expert in range(w.shape[0]):
        sel = expert_ids == expert
        if not bool(sel.any()):
            continue
        y[sel] = F.linear(x[x_index[sel]], w[expert].t())
    return y


class GroupedBF16MoEBlock(nn.Module):
    @classmethod
    @torch.no_grad()
    def from_qwen2_moe_block(cls, moe_block: nn.Module) -> "GroupedBF16MoEBlock":
        block = cls()
        block.gate = moe_block.gate
        block.shared_expert = getattr(moe_block, "shared_expert", None)
        block.shared_expert_gate = getattr(moe_block, "shared_expert_gate", None)
        block.top_k = moe_block.top_k
        block.norm_topk_prob = bool(getattr(moe_block, "norm_topk_prob", False))
        block.num_experts = len(moe_block.experts)
        gate_up, down = [], []
        hidden = intermediate = None
        for expert in moe_block.experts:
            hidden, intermediate = expert.gate_proj.in_features, expert.gate_proj.out_features
            gate_up.append(torch.cat((expert.gate_proj.weight.t(), expert.up_proj.weight.t()), 1))
            down.append(expert.down_proj.weight.t())
        block.hidden_size, block.intermediate_size = hidden, intermediate
        block.register_buffer("gate_up_w", torch.stack(gate_up).to(torch.bfloat16).contiguous())
        block.register_buffer("down_w", torch.stack(down).to(torch.bfloat16).contiguous())
        return block.train(moe_block.training)

    def weight_bytes(self) -> int:
        return (self.gate_up_w.numel() + self.down_w.numel()) * self.gate_up_w.element_size()

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shape = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, shape[-1])
        n_tok = hidden_states.shape[0]
        router_logits = self.gate(hidden_states)
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected = torch.topk(routing_weights, self.top_k, dim=-1)
        if self.norm_topk_prob:
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(hidden_states.dtype)
        flat_ids = selected.reshape(-1)
        flat_w = routing_weights.reshape(-1)
        m_total = flat_ids.numel()
        use_triton = HAS_TRITON and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
        if use_triton:
            bm = moe_block_m(m_total)
            tiles = build_moe_tile_map(flat_ids, self.num_experts, bm)
            gate_up = grouped_bf16_moe_linear(
                hidden_states, self.gate_up_w, *tiles, m_total, self.top_k, True, block_m=bm,
            )
            hidden = F.silu(gate_up[:, :self.intermediate_size]) * gate_up[:, self.intermediate_size:]
            routed = grouped_bf16_moe_linear(
                hidden, self.down_w, *tiles, m_total, self.top_k, False, flat_w, bm,
            )
        else:
            tok = torch.arange(n_tok, device=hidden_states.device).repeat_interleave(self.top_k)
            gate_up = _ref_grouped_bf16_linear(hidden_states, self.gate_up_w, flat_ids, tok)
            hidden = F.silu(gate_up[:, :self.intermediate_size]) * gate_up[:, self.intermediate_size:]
            routed = _ref_grouped_bf16_linear(
                hidden, self.down_w, flat_ids, torch.arange(m_total, device=hidden_states.device),
            )
            routed = routed * flat_w[:, None]
        final = routed.view(n_tok, self.top_k, self.hidden_size).sum(1)
        if self.shared_expert is not None:
            final = final + F.sigmoid(self.shared_expert_gate(hidden_states)) * self.shared_expert(hidden_states)
        return final.reshape(shape), router_logits
