import numpy as np

def kfold_split(N: int, k: int, shuffle: bool = True, seed: int = 0) -> list:
    indices = np.arange(N)

    if shuffle:
        indices = np.random.default_rng(seed).permutation(indices)

    folds = np.array_split(indices, k)
    result = []

    for i in range(k):
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])

        result.append({
            "train_idx": train_idx,
            "val_idx": folds[i]
        })

    return result
