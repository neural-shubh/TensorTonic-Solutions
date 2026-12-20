import torch

def identity_block(x, W1, W2):
  residual = x

  h1 = x @ W1.T
  h1 = torch.relu(h1)

  h2 = h1 @ W2.T 
  h2 = h2 + residual

  output = torch.relu(h2)
  
  return output