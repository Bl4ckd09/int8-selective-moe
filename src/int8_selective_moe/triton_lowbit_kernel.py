"""Fused CUDA groupwise W4A16/W2A16 inference with BF16 activations."""

from math import prod

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    HAS_TRITON = False
else:
    HAS_TRITON = True


def pack_int32_k(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack [N, K_pad] codes into little-endian [K_words, N] int32 words."""
    if bits not in (2, 4):
        raise ValueError("int32 K-packing requires 2 or 4 bits")
    n, k_pad = codes.shape
    pack = 32 // bits
    shifts = torch.arange(pack, device=codes.device, dtype=torch.int32) * bits
    words = (codes.reshape(n, k_pad // pack, pack).int() << shifts).sum(-1, dtype=torch.int32)
    return words.t().contiguous()


def unpack_int32_k(packed: torch.Tensor, k_pad: int, bits: int) -> torch.Tensor:
    """Unpack [K_words, N] to uint8 [N, K_pad], excluding any word padding."""
    if bits not in (2, 4):
        raise ValueError("int32 K-packing requires 2 or 4 bits")
    words, n = packed.shape
    shifts = torch.arange(32 // bits, device=packed.device, dtype=torch.int32) * bits
    codes = ((packed.t().unsqueeze(-1) >> shifts) & ((1 << bits) - 1)).to(torch.uint8)
    return codes.reshape(n, words * (32 // bits))[:, :k_pad]


if HAS_TRITON:
    @triton.autotune(
        configs=[
            triton.Config({"BM": bm, "BN": bn, "BK": 64}, num_warps=4 if bm < 128 else 8, num_stages=3)
            for bm in (16, 32, 64, 128) for bn in (64, 128)
        ],
        key=["M_BUCKET", "N", "K", "BITS", "GROUP_SIZE", "HAS_BIAS"],
    )
    @triton.jit(do_not_specialize=["M", "M_BUCKET"])
    def _groupwise_lowbit_matmul_kernel(
        X, QW, SCALES, ZEROS, BIAS, Y,
        M, M_BUCKET, N: tl.constexpr, K: tl.constexpr, K_PAD: tl.constexpr,
        XM, XK, BS, BITS: tl.constexpr, GROUP_SIZE: tl.constexpr,
        HAS_BIAS: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tiles_m = tl.cdiv(M, BM)
        tiles_n = tl.cdiv(N, BN)
        group_tiles = GROUP_SIZE_M * tiles_n
        first_m = pid // group_tiles * GROUP_SIZE_M
        group_m = tl.minimum(tiles_m - first_m, GROUP_SIZE_M)
        m = (first_m + (pid % group_tiles) % group_m) * BM + tl.arange(0, BM)
        n = ((pid % group_tiles) // group_m) * BN + tl.arange(0, BN)
        PACK: tl.constexpr = 32 // BITS
        rk = tl.arange(0, BK)
        rw = tl.arange(0, BK // PACK)
        shifts = tl.arange(0, PACK) * BITS
        acc = tl.full((BM, BN), 0, tl.float32)
        for block in range(tl.cdiv(K, BK)):
            k = block * BK + rk
            a = tl.load(X + m[:, None] * XM + k[None, :] * XK,
                        (m[:, None] < M) & (k[None, :] < K), other=0).to(tl.bfloat16)
            word = block * (BK // PACK) + rw
            packed = tl.load(QW + word[:, None] * N + n[None, :],
                             (word[:, None] * PACK < K_PAD) & (n[None, :] < N), other=0)
            q = tl.reshape((packed[:, None, :] >> shifts[None, :, None]) & ((1 << BITS) - 1), (BK, BN))
            if GROUP_SIZE == BK:
                group = block + tl.arange(0, 1)
            else:
                group = k // GROUP_SIZE
            offsets = group[:, None] * N + n[None, :]
            valid = (group[:, None] < K_PAD // GROUP_SIZE) & (n[None, :] < N)
            scale = tl.load(SCALES + offsets, valid, other=0).to(tl.float32)
            zero = tl.load(ZEROS + offsets, valid, other=0).to(tl.float32)
            b = (q.to(tl.float32) * scale + zero).to(tl.bfloat16)
            acc = tl.dot(a, b, acc, out_dtype=tl.float32)
        if HAS_BIAS:
            bias = tl.load(BIAS + n * BS, n < N, other=0).to(tl.float32)
            acc += bias[None, :]
        tl.store(Y + m[:, None] * N + n[None, :], acc.to(tl.bfloat16),
                 (m[:, None] < M) & (n[None, :] < N))


def triton_groupwise_linear(
    x: torch.Tensor, qw_int32: torch.Tensor, scales_t: torch.Tensor, zeros_t: torch.Tensor,
    k_orig: int, bits: int, group_size: int, bias: torch.Tensor | None = None,
) -> torch.Tensor:
    if not HAS_TRITON or not x.is_cuda or x.dtype != torch.bfloat16:
        raise RuntimeError("Triton groupwise linear requires CUDA BF16 activations and Triton")
    if x.shape[-1] != k_orig:
        raise ValueError(f"expected {k_orig} input features, got {x.shape[-1]}")
    leading = x.shape[:-1]
    m, n = prod(leading), qw_int32.shape[1]
    y = x.new_empty((m, n))
    if m and n:
        x = x.reshape(m, k_orig)
        m_bucket = max(16, min(4096, triton.next_power_of_2(m)))
        grid = lambda meta: (triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"]),)
        with torch.cuda.device(x.device):
            _groupwise_lowbit_matmul_kernel[grid](
                x, qw_int32, scales_t, zeros_t, bias, y, m, m_bucket, n, k_orig,
                scales_t.shape[0] * group_size, *x.stride(), bias.stride(0) if bias is not None else 0,
                bits, group_size, bias is not None, 8,
            )
    return y.reshape(*leading, n)
