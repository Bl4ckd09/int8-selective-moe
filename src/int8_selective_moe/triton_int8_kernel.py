"""CUDA W8A8 linear. Weights stay row-major [N, K]; the dot reads W.T by stride."""

from math import prod

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except ImportError:
    HAS_TRITON = False
else:
    HAS_TRITON = True


if HAS_TRITON:
    @triton.jit
    def _quantize_rowwise_int8_kernel(X, Q, S, K: tl.constexpr, XM, XK, BLOCK: tl.constexpr):
        m = tl.program_id(0)
        k = tl.arange(0, BLOCK)
        x = tl.load(X + m * XM + k * XK, k < K, other=0).to(tl.float32)
        max_abs = tl.abs(x)
        for start in range(BLOCK, K, BLOCK):
            col = start + k
            tile = tl.load(X + m * XM + col * XK, col < K, other=0).to(tl.float32)
            max_abs = tl.maximum(max_abs, tl.abs(tile))
        scale = tl.maximum(tl.div_rn(tl.max(max_abs, 0), 127.0), 1e-8)

        if K <= BLOCK:
            code = tl.clamp(libdevice.rint(tl.div_rn(x, scale)), -127.0, 127.0).to(tl.int8)
            tl.store(Q + m * K + k, code, k < K)
        else:
            for start in range(0, K, BLOCK):
                col = start + k
                tile = tl.load(X + m * XM + col * XK, col < K, other=0).to(tl.float32)
                code = tl.clamp(libdevice.rint(tl.div_rn(tile, scale)), -127.0, 127.0).to(tl.int8)
                tl.store(Q + m * K + col, code, col < K)
        tl.store(S + m, scale)

    @triton.autotune(
        configs=[
            triton.Config({"BM": 16, "BN": 64, "BK": 64}, num_warps=4, num_stages=3),
            triton.Config({"BM": 32, "BN": 64, "BK": 64}, num_warps=4, num_stages=4),
            triton.Config({"BM": 64, "BN": 128, "BK": 64}, num_warps=4, num_stages=4),
            triton.Config({"BM": 128, "BN": 128, "BK": 64}, num_warps=8, num_stages=4),
            triton.Config({"BM": 64, "BN": 128, "BK": 128}, num_warps=4, num_stages=3),
        ],
        key=["M_BUCKET", "N", "K", "HAS_BIAS"],
    )
    @triton.jit(do_not_specialize=["M", "M_BUCKET"])
    def _int8_matmul_dequant_kernel(
        X, W, XS, WS, BIAS, Y,
        M, M_BUCKET, N: tl.constexpr, K: tl.constexpr,
        XM, XK, WN, WK, XSS, WSS, BS,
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
        rk = tl.arange(0, BK)
        acc = tl.full((BM, BN), 0, tl.int32)
        for block in range(tl.cdiv(K, BK)):
            k = block * BK + rk
            a = tl.load(X + m[:, None] * XM + k[None, :] * XK,
                        (m[:, None] < M) & (k[None, :] < K), other=0)
            b = tl.load(W + k[:, None] * WK + n[None, :] * WN,
                        (k[:, None] < K) & (n[None, :] < N), other=0)
            acc = tl.dot(a, b, acc, out_dtype=tl.int32)
        xs = tl.load(XS + m * XSS, m < M, other=0)
        ws = tl.load(WS + n * WSS, n < N, other=0)
        y = acc.to(tl.float32) * xs[:, None] * ws[None, :]
        if HAS_BIAS:
            bias = tl.load(BIAS + n * BS, n < N, other=0).to(tl.float32)
            y += bias[None, :]
        tl.store(Y + m[:, None] * N + n[None, :], y,
                 (m[:, None] < M) & (n[None, :] < N))


def quantize_activations_per_row_triton(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if not HAS_TRITON or not x.is_cuda:
        raise RuntimeError("Triton row quantization requires CUDA and Triton")
    m, k = x.shape
    q = torch.empty((m, k), device=x.device, dtype=torch.int8)
    s = torch.empty(m, device=x.device, dtype=torch.float32)
    if not k:
        s.fill_(1e-8)
    elif m:
        block = min(4096, triton.next_power_of_2(k))
        with torch.cuda.device(x.device):
            _quantize_rowwise_int8_kernel[(m,)](x, q, s, k, *x.stride(), block)
    return q, s


def triton_int8_matmul(
    x_q: torch.Tensor, w_q: torch.Tensor, x_s: torch.Tensor, w_s: torch.Tensor,
    bias: torch.Tensor | None = None, *, output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    if not HAS_TRITON or not x_q.is_cuda:
        raise RuntimeError("Triton INT8 matmul requires CUDA and Triton")
    m, k = x_q.shape
    n = w_q.shape[0]
    if output_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Expected BF16 or FP16 output")
    y = torch.empty((m, n), device=x_q.device, dtype=output_dtype)
    if m and n:
        m_bucket = max(16, min(4096, triton.next_power_of_2(m)))
        grid = lambda meta: (triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"]),)
        with torch.cuda.device(x_q.device):
            _int8_matmul_dequant_kernel[grid](
                x_q, w_q, x_s, w_s, bias, y, m, m_bucket, n, k,
                *x_q.stride(), *w_q.stride(), x_s.stride(0), w_s.stride(0),
                bias.stride(0) if bias is not None else 0, bias is not None, 8,
            )
    return y


def triton_dynamic_int8_linear(
    x: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor, bias: torch.Tensor | None = None,
) -> torch.Tensor:
    leading = x.shape[:-1]
    x_q, x_s = quantize_activations_per_row_triton(x.reshape(prod(leading), x.shape[-1]))
    dtype = torch.float16 if x.dtype == torch.float16 else torch.bfloat16
    out = triton_int8_matmul(x_q, w_q, x_s, w_s, bias, output_dtype=dtype)
    return out.reshape(*leading, w_q.shape[0])
