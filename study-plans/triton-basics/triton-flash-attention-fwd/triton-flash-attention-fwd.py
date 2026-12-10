import torch
import triton
import triton.language as tl
import math


@triton.jit
def flash_attention_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, out_ptr,
    N_q, N_k, D, scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr
):
    pid = tl.program_id(0)

    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)

    q = tl.load(
        Q_ptr + offs_m[:, None] * D + offs_d[None, :],
        mask=(offs_m[:, None] < N_q) & (offs_d[None, :] < D),
        other=0.0
    )

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_DMODEL), dtype=tl.float32)

    for start_n in range(0, N_k, BLOCK_N):
        current_n = start_n + offs_n

        k = tl.load(
            K_ptr + current_n[:, None] * D + offs_d[None, :],
            mask=(current_n[:, None] < N_k) & (offs_d[None, :] < D),
            other=0.0
        )

        v = tl.load(
            V_ptr + current_n[:, None] * D + offs_d[None, :],
            mask=(current_n[:, None] < N_k) & (offs_d[None, :] < D),
            other=0.0
        )

        qk = tl.dot(q, tl.trans(k), input_precision="ieee") * scale

        qk = tl.where(
            current_n[None, :] < N_k,
            qk,
            float("-inf")
        )

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)

        l_i = alpha * l_i + tl.sum(p, axis=1)

        acc = (
            acc * alpha[:, None]
            + tl.dot(p, v, input_precision="ieee")
        )

        m_i = m_ij

    acc = acc / l_i[:, None]

    tl.store(
        out_ptr + offs_m[:, None] * D + offs_d[None, :],
        acc,
        mask=(offs_m[:, None] < N_q) & (offs_d[None, :] < D)
    )


def solve(Q, K, V, out):
    N_q, D = Q.shape
    N_k = K.shape[0]

    BLOCK_M = 16
    BLOCK_N = 32
    BLOCK_DMODEL = max(32, triton.next_power_of_2(D))

    grid = (triton.cdiv(N_q, BLOCK_M),)

    flash_attention_fwd_kernel[grid](
        Q, K, V, out,
        N_q, N_k, D,
        1.0 / math.sqrt(D),
        BLOCK_M,
        BLOCK_N,
        BLOCK_DMODEL
    )
