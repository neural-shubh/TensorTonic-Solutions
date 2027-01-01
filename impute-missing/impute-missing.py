import numpy as np

def impute_missing(X, strategy):
    X = np.asarray(X, dtype=float)

    was_1d = X.ndim == 1

    if was_1d:
        X = X.reshape(-1, 1)

    result = X.copy()

    for col in range(X.shape[1]):
        column = X[:, col]

        observed = column[~np.isnan(column)]

        if len(observed) == 0:
            fill_value = 0.0
        elif strategy == "mean":
            fill_value = np.mean(observed)
        else:
            fill_value = np.median(observed)

        mask = np.isnan(column)
        result[mask, col] = fill_value

    if was_1d:
        result = result.ravel()

    return result