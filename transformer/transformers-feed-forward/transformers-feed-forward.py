import torch
import torch.nn.functional as F

def feed_forward(x: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor,
                 W2: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    hidden = F.relu(x @ W1 + b1)

    return hidden @ W2 + b2
    pass
