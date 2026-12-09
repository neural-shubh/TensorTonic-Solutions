import math
import torch

def multi_head_causal_attention(x: torch.Tensor, w_qkv: torch.Tensor, b_qkv: torch.Tensor, w_proj: torch.Tensor, b_proj: torch.Tensor, heads: int) -> torch.Tensor:
  B, T, D = x.shape
  head_dim = D // heads

  qkv = x @ w_qkv + b_qkv
  q, k, v = torch.chunk(qkv, 3, dim=-1)

  q = q.reshape(B, T, heads, head_dim).transpose(1, 2)
  k = k.reshape(B, T, heads, head_dim).transpose(1, 2)
  v = v.reshape(B, T, heads, head_dim).transpose(1, 2)

  scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)

  mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
  scores = scores.masked_fill(mask, float("-inf"))
  weights = torch.softmax(scores, dim=-1)
  output = weights @ v
  output = output.transpose(1, 2)
  output = output.contiguous().reshape(B, T, D)

  final_proj = output @ w_proj + b_proj
  return final_proj