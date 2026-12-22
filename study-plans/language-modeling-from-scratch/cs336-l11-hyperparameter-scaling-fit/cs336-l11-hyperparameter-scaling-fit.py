import torch

def hyperparameter_scaling_fit(
    model_scales: torch.Tensor,
    learning_rates: torch.Tensor,
    batch_sizes: torch.Tensor,
    measured_losses: torch.Tensor,
    target_scale: int | float,
) -> dict:

    device = model_scales.device
    dtype = torch.float64

    scales = model_scales.to(dtype=dtype)
    lrs = learning_rates.to(dtype=dtype)
    batches = batch_sizes.to(dtype=dtype)
    losses = measured_losses.to(dtype=dtype)

    num_scales = scales.numel()
    num_batches = batches.numel()

    optimal_lrs = []
    optimal_batches = []
    optima = []

    # Find the best learning rate and batch size per scale
    for i in range(num_scales):

        flat_losses = losses[i].reshape(-1)

        # First minimum wins, including ties
        best_idx = torch.argmin(flat_losses).item()

        lr_idx, batch_idx = divmod(best_idx, num_batches)

        best_lr = lrs[lr_idx]
        best_batch = batches[batch_idx]
        best_loss = flat_losses[best_idx]

        optimal_lrs.append(best_lr)
        optimal_batches.append(best_batch)

        optima.append({
            "model_scale": float(scales[i].item()),
            "learning_rate": float(best_lr.item()),
            "batch_size": float(best_batch.item()),
            "loss": float(best_loss.item())
        })

    # Log-space fitting
    log_scales = torch.log(scales)

    X = torch.stack(
        [
            torch.ones_like(log_scales),
            log_scales
        ],
        dim=1
    )

    log_lrs = torch.log(torch.stack(optimal_lrs))
    log_batches = torch.log(torch.stack(optimal_batches))

    # Fit learning-rate scaling
    lr_coefficients = torch.linalg.lstsq(
        X, log_lrs
    ).solution

    log_a_lr, b_lr = lr_coefficients.unbind()

    fitted_log_lrs = X @ lr_coefficients
    lr_residuals = log_lrs - fitted_log_lrs

    a_lr = torch.exp(log_a_lr)

    # Fit batch-size scaling
    batch_coefficients = torch.linalg.lstsq(
        X, log_batches
    ).solution

    log_a_batch, b_batch = batch_coefficients.unbind()

    fitted_log_batches = X @ batch_coefficients
    batch_residuals = log_batches - fitted_log_batches

    a_batch = torch.exp(log_a_batch)

    # Predict at target scale
    target = torch.tensor(
        target_scale,
        dtype=dtype,
        device=device
    )

    target_lr = a_lr * target.pow(b_lr)
    target_batch = a_batch * target.pow(b_batch)

    return {
        "optima": optima,

        "learning_rate_coefficient": float(a_lr.item()),
        "learning_rate_exponent": float(b_lr.item()),

        "batch_size_coefficient": float(a_batch.item()),
        "batch_size_exponent": float(b_batch.item()),

        "learning_rate_residuals": lr_residuals,
        "batch_size_residuals": batch_residuals,

        "target_learning_rate": float(target_lr.item()),
        "target_batch_size": float(target_batch.item())
    }
