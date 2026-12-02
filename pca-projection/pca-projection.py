import numpy as np

def pca_projection(X: list, k: int) -> list:
  n_components = k
  
  X = np.array(X)
  mean = np.mean(X, axis=0)
  X_standardized = X - mean

  cov_mat = np.cov(X_standardized.T)

  eigenvalues, eigenvectors = np.linalg.eigh(cov_mat)

  sorted = np.argsort(eigenvalues)[::-1]
  eigenvalues = eigenvalues[sorted]
  eigenvectors = eigenvectors[:, sorted]

  components = eigenvectors[:, :n_components]

  total_variance = np.sum(eigenvalues)
  X_projected = np.dot(X_standardized, components)

  return X_projected.tolist()