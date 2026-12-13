import torch

def bert_pooler(hidden_states: torch.Tensor, W_pool: torch.Tensor, b_pool: torch.Tensor) -> torch.Tensor:
  cls_states = hidden_states[:, 0, :]
  projected = cls_states @ W_pool + b_pool
  output = torch.tanh(projected)

  return output