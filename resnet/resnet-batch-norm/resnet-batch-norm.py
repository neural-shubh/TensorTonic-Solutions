import torch

def batch_norm_block(
    x: torch.Tensor,
    W1: torch.Tensor,
    W2: torch.Tensor,
    gamma1: torch.Tensor,
    beta1: torch.Tensor,
    gamma2: torch.Tensor,
    beta2: torch.Tensor,
    mode: str,
) -> dict:

    def batch_norm(v, gamma, beta):
        mean = v.mean(dim=0)
        var = ((v - mean) ** 2).mean(dim=0)

        return gamma * (v - mean) / torch.sqrt(var + 1e-5) + beta

    if mode == "post":
        h1 = x @ W1
        h1 = batch_norm(h1, gamma1, beta1)
        h1 = torch.relu(h1)

        h2 = h1 @ W2
        h2 = batch_norm(h2, gamma2, beta2)

        output = torch.relu(h2 + x)

    else:
        h1 = batch_norm(x, gamma1, beta1)
        h1 = torch.relu(h1)

        h2 = h1 @ W1
        h2 = batch_norm(h2, gamma2, beta2)
        h2 = torch.relu(h2)

        h3 = h2 @ W2
        output = h3 + x

    return {
        "output": output,
        "mode": mode
    }