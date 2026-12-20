import torch

def compute_gradient_with_skip(gradients_F: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    g = x.clone()

    for J in gradients_F:
        g = g + torch.matmul(g, J)

    return g


def compute_gradient_without_skip(gradients_F: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    g = x.clone()

    for J in gradients_F:
        g = torch.matmul(g, J)

    return g