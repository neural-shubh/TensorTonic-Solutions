import numpy as np

def softmax(x):
  x = np.asarray(x, dtype=float)

  if x.ndim == 1:
    max_val = np.max(x)
    sub = x - max_val
    e = np.exp(sub)
    sum = np.sum(e)

  else:
    max_val = np.max(x, axis=1, keepdims=True)
    sub = x - max_val
    e = np.exp(sub)
    sum = np.sum(e, axis=1, keepdims=True)

  result = e/sum

  return result