import numpy as np

def knn_distance(X_train, X_test, k):

    X_train = np.array(X_train)
    X_test = np.array(X_test)

    if X_train.ndim == 1:
        X_train = X_train.reshape(-1, 1)

    if X_test.ndim == 1:
        X_test = X_test.reshape(-1, 1)

    all_indices = []

    for query in X_test:
        distances = np.sqrt(np.sum((X_train - query) ** 2, axis=1))

        indices = np.argsort(distances)[:k]

        if len(indices) < k:
            padding = np.full(k - len(indices), -1, dtype=int)
            indices = np.concatenate((indices, padding))

        all_indices.append(indices)

    return np.array(all_indices, dtype=int).reshape(-1, k)