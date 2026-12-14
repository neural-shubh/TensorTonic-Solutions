import numpy as np

def global_avg_pool(x: np.ndarray) -> np.ndarray:

    if x.ndim == 3:
        output = np.mean(x, axis=(1, 2))

    elif x.ndim == 4:
        output = np.mean(x, axis=(2, 3))

    else:
        raise ValueError("Input must be 3D or 4D")

    return output