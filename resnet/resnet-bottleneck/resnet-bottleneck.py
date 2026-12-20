import torch

def bottleneck_block(x, W1, W2, W3, Ws):
  residual = x if Ws is None else x @ Ws

  h1 = x @ W1
  h1 = torch.relu(h1)

  h2 = h1 @ W2
  h2 = torch.relu(h2)

  h3 = h2 @ W3

  output = torch.relu(h3 + residual)

  return output