import torch
import triton
import triton.language as tl


@triton.jit
def split_k_matmul_kernel(
    A, B, Out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,

    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,

    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr
):
    pid = tl.program_id(0)

    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    pid_k = pid // (num_pid_m * num_pid_n)
    pid_m = (pid // num_pid_n) % num_pid_m
    pid_n = pid % num_pid_n

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    # Split the K dimension
    chunk_k = tl.cdiv(K, SPLIT_K)

    start_k = pid_k * chunk_k
    end_k = tl.minimum(start_k + chunk_k, K)

    acc = tl.zeros(
        (BLOCK_M, BLOCK_N),
        dtype=tl.float32
    )

    # Compute partial matrix multiplication
    for ki in range(tl.cdiv(chunk_k, BLOCK_K)):
        current_k = start_k + ki * BLOCK_K + rk

        a = tl.load(
            A + rm[:, None] * stride_am
              + current_k[None, :] * stride_ak,
            mask=(rm[:, None] < M)
                 & (current_k[None, :] < end_k),
            other=0.0
        )

        b = tl.load(
            B + current_k[:, None] * stride_bk
              + rn[None, :] * stride_bn,
            mask=(current_k[:, None] < end_k)
                 & (rn[None, :] < N),
            other=0.0
        )

        acc += tl.dot(
            a,
            b,
            input_precision="ieee"
        )

    # Accumulate partial results atomically
    out_ptrs = (
        Out
        + rm[:, None] * stride_om
        + rn[None, :] * stride_on
    )

    mask = (rm[:, None] < M) & (rn[None, :] < N)

    tl.atomic_add(
        out_ptrs,
        acc,
        mask=mask,
        sem="relaxed"
    )


def solve(A, B, out):
    M, K = A.shape
    _, N = B.shape

    BLOCK_M = 32
    BLOCK_N = 64
    BLOCK_K = 32
    SPLIT_K = 4

    # Initialize output before atomic additions
    out.zero_()

    grid = (
        triton.cdiv(M, BLOCK_M)
        * triton.cdiv(N, BLOCK_N)
        * SPLIT_K,
    )

    split_k_matmul_kernel[grid](
        A,
        B,
        out,
        M,
        N,
        K,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        SPLIT_K
    )

    return out
