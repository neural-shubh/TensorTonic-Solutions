
import math
import torch

def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple:
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1])

    seq_len = q.shape[-2]
    mask = torch.triu(
        torch.ones(seq_len, seq_len, device=q.device),
        diagonal=1
    ).bool()

    scores = scores.masked_fill(mask, float("-inf"))

    weights = torch.softmax(scores, dim=-1)
    output = torch.matmul(weights, v)

    return output, weights
