import torch
import math

def positional_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    positions = torch.arange(seq_len).unsqueeze(1)
    dimensions = torch.arange(0, d_model, 2)

    div_term = torch.exp(dimensions * (-math.log(10000.0) / d_model))

    pe = torch.zeros(seq_len, d_model)
    angles = positions * div_term

    pe[:, 0::2] = torch.sin(angles)
    pe[:, 1::2] = torch.cos(angles)

    return pe