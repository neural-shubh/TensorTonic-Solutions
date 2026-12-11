import numpy as np

def dropout(x, p, rng=None):
  x = np.asarray(x)
  if rng is None:
    rng = np.random.default_rng()
  
  random_numbers = rng.random(x.shape)

  mask = (random_numbers >= p)
  mask_scaled = mask.astype(float) / (1.0 - p)

  y = x * mask_scaled

  return y, mask_scaled