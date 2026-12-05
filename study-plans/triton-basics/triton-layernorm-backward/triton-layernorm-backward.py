import torch
import triton
import triton.language as tl


@triton.jit
def layernorm_bwd_kernel(
    x_ptr, gamma_ptr, dy_ptr,
    dx_ptr, dgamma_ptr, dbeta_ptr,
    stride_x_row, stride_dy_row, stride_dx_row,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x_ptrs = x_ptr + row_idx * stride_x_row + cols
    dy_ptrs = dy_ptr + row_idx * stride_dy_row + cols
    dx_ptrs = dx_ptr + row_idx * stride_dx_row + cols

    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
    gamma = tl.load(gamma_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptrs, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / N
    x_centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(x_centered * x_centered, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    x_hat = tl.where(mask, x_centered * rstd, 0.0)

    tl.atomic_add(dgamma_ptr + cols, dy * x_hat, mask=mask)
    tl.atomic_add(dbeta_ptr + cols, dy, mask=mask)

    dx_hat = dy * gamma
    c1 = tl.sum(dx_hat, axis=0) / N
    c2 = tl.sum(dx_hat * x_hat, axis=0) / N
    dx = rstd * (dx_hat - c2 * x_hat - c1)

    tl.store(dx_ptrs, dx.to(dx_ptr.dtype.element_ty), mask=mask)


def solve(
    x: torch.Tensor, gamma: torch.Tensor, dy: torch.Tensor,
    dx_out: torch.Tensor, dgamma_out: torch.Tensor, dbeta_out: torch.Tensor,
    eps: float,
) -> None:
    """Launch the LayerNorm backward kernel: one program per row, atomic reductions for dgamma and dbeta."""
    M, N = x.shape
    BLOCK_SIZE = triton.next_power_of_2(N)
    dgamma_out.zero_()
    dbeta_out.zero_()
    grid = (M,)
    layernorm_bwd_kernel[grid](
        x, gamma, dy,
        dx_out, dgamma_out, dbeta_out,
        x.stride(0), dy.stride(0), dx_out.stride(0),
        N, eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )