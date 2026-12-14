import numpy as np

def batch_norm_forward(x: list, gamma: list, beta: list, eps: float = 1e-5) -> np.ndarray:
    x = np.array(x)
    gamma = np.array(gamma)
    beta = np.array(beta)

    if x.ndim == 2:
        mean = np.mean(x, axis=0, keepdims=True)
        variance = np.var(x, axis=0, keepdims=True)

    elif x.ndim == 4:
        mean = np.mean(x, axis=(0, 2, 3), keepdims=True)
        variance = np.var(x, axis=(0, 2, 3), keepdims=True)

        gamma = gamma.reshape(1, -1, 1, 1)
        beta = beta.reshape(1, -1, 1, 1)

    else:
        raise ValueError("Input must be 2D or 4D")

    batch_norm = (x - mean) / np.sqrt(variance + eps)

    output = gamma * batch_norm + beta

    return output
