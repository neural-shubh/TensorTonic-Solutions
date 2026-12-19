import torch

def ddim_step(
    x_t: torch.Tensor,
    predicted_noise: torch.Tensor,
    t: int,
    t_prev: int,
    alpha_bars: torch.Tensor,
    eta: float,
    noise: torch.Tensor,
    clip_sample: bool,
) -> dict:

    alpha_t = alpha_bars[t]

    if t_prev >= 0:
        alpha_prev = alpha_bars[t_prev]
    else:
        alpha_prev = torch.ones_like(alpha_t)

    pred_x0 = (
        x_t - torch.sqrt(1 - alpha_t) * predicted_noise
    ) / torch.sqrt(alpha_t)

    if clip_sample:
        pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)

        predicted_noise = (
            x_t - torch.sqrt(alpha_t) * pred_x0
        ) / torch.sqrt(1 - alpha_t)

    sigma = eta * torch.sqrt(
        (1 - alpha_prev) / (1 - alpha_t)
    ) * torch.sqrt(
        1 - alpha_t / alpha_prev
    )

    direction = torch.sqrt(
        (1 - alpha_prev - sigma ** 2).clamp_min(0)
    )

    x_prev = (
        torch.sqrt(alpha_prev) * pred_x0
        + direction * predicted_noise
        + sigma * noise
    )

    return {
        "x_prev": x_prev,
        "pred_x0": pred_x0
    }
