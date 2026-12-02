import torch
import torch.nn.functional as F
import math

def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
  d_k = Q.size(-1)
  mask = None

  score = torch.matmul(Q, K.transpose(-2, -1))
  score = score / math.sqrt(d_k)

  if mask is not None:
    score = score.masked_fill(mask == 0, float("-inf"))
  
  attention_weights = F.softmax(score, dim=-1)
  output = torch.matmul(attention_weights, V)

  return output