import torch

def conv_block(x: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor, Ws: torch.Tensor) -> torch.Tensor:
    residual = x @ Ws

    h1 = x @ W1
    h1 = torch.relu(h1)

    h2 = h1 @ W2

    y = torch.relu(h2 + residual)

    return y