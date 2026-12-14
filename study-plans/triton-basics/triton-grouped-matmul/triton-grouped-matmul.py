import torch
import triton
import triton.language as tl


@triton.jit
def grouped_matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(0)

    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M

    group_size_m = tl.minimum(
        num_pid_m - first_pid_m,
        GROUP_SIZE_M
    )

    pid_m = first_pid_m + (pid % num_pid_in_group) % group_size_m
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(tl.cdiv(K, BLOCK_K)):
        k_offsets = k * BLOCK_K + offs_k

        a = tl.load(
            a_ptr + offs_m[:, None] * stride_am
            + k_offsets[None, :] * stride_ak,
            mask=(offs_m[:, None] < M) & (k_offsets[None, :] < K),
            other=0
        )

        b = tl.load(
            b_ptr + k_offsets[:, None] * stride_bk
            + offs_n[None, :] * stride_bn,
            mask=(k_offsets[:, None] < K) & (offs_n[None, :] < N),
            other=0
        )

        acc += tl.dot(a, b, input_precision="ieee")

    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    c_ptrs = (
        c_ptr
        + offs_cm[:, None] * stride_cm
        + offs_cn[None, :] * stride_cn
    )

    tl.store(
        c_ptrs,
        acc,
        mask=(offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    )


def solve(A: torch.Tensor, B: torch.Tensor, out: torch.Tensor) -> None:
    M, K = A.shape
    K2, N = B.shape

    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_K = 32
    GROUP_SIZE_M = 8

    grid = (
        triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),
    )

    grouped_matmul_kernel[grid](
        A, B, out,
        M, N, K,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        GROUP_SIZE_M=GROUP_SIZE_M,
    )
