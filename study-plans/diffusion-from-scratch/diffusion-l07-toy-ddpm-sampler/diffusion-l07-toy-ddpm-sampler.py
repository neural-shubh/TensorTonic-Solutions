import torch
import math

def toy_ddpm_sample(x_T, betas, noise, params, embed_dim, clip_value):
    T = betas.shape[0]
    N, D = x_T.shape

    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)

    x = x_T.clone()
    pred_x0_list = []

    half = embed_dim // 2

    freq = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, dtype=x.dtype, device=x.device)
        / half
    )

    for k, t in enumerate(range(T - 1, -1, -1)):

        alpha_bar_t = alpha_bars[t]

        if t == 0:
            alpha_bar_prev = torch.ones_like(alpha_bar_t)
        else:
            alpha_bar_prev = alpha_bars[t - 1]

        # Timestep embedding
        time = torch.tensor(t, dtype=x.dtype, device=x.device)

        angles = time * freq

        embedding = torch.cat([
            torch.cos(angles),
            torch.sin(angles)
        ])

        if embed_dim % 2 == 1:
            embedding = torch.cat([
                embedding,
                torch.zeros(1, dtype=x.dtype, device=x.device)
            ])

        embedding = embedding.unsqueeze(0).expand(N, -1)

        # Noise prediction network
        features = torch.cat([x, embedding], dim=1)

        hidden = features @ params["W1"] + params["b1"]

        hidden = torch.nn.functional.silu(hidden)

        eps = hidden @ params["W2"] + params["b2"]

        # Predict clean sample
        pred_x0 = (
            x - torch.sqrt(1.0 - alpha_bar_t) * eps
        ) / torch.sqrt(alpha_bar_t)

        if clip_value is not None:
            pred_x0 = pred_x0.clamp(-clip_value, clip_value)

        pred_x0_list.append(pred_x0)

        # DDPM posterior mean
        beta_t = betas[t]
        alpha_t = alphas[t]

        mean = (
            beta_t * torch.sqrt(alpha_bar_prev)
            / (1.0 - alpha_bar_t)
        ) * pred_x0 + (
            (1.0 - alpha_bar_prev) * torch.sqrt(alpha_t)
            / (1.0 - alpha_bar_t)
        ) * x

        # Posterior variance
        variance = (
            beta_t * (1.0 - alpha_bar_prev)
            / (1.0 - alpha_bar_t)
        )

        # Reverse sampling
        if t == 0:
            x = mean
        else:
            x = mean + torch.sqrt(variance) * noise[k]

    return {
        "samples": x,
        "pred_x0": torch.stack(pred_x0_list)
    }
