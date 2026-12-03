import numpy as np

def stratified_split(X, y, test_size, seed):
    X = np.asarray(X)
    y = np.asarray(y)

    rng = np.random.default_rng(seed)
    train_indices = []
    test_indices = []

    y_unique = np.unique(y)
    for cls in y_unique:
      class_indices = np.flatnonzero(y == cls)

      y_test = round(len(class_indices) * test_size)
      y_test = min(y_test, len(class_indices) - 1)

      shuffle = rng.permutation(class_indices)

      test_indices.append(shuffle[:y_test])
      train_indices.append(shuffle[y_test:])
    
    train_indices = np.concatenate(train_indices)
    test_indices = np.concatenate(test_indices)

    train_indices = np.sort(train_indices)
    test_indices = np.sort(test_indices)

    return {
        "X_train" : X[train_indices],
        "X_test" : X[test_indices],
        "y_train" : y[train_indices],
        "y_test" : y[test_indices]
    }