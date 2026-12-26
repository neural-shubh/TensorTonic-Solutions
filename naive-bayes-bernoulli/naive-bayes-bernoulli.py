import numpy as np

def naive_bayes_bernoulli(X_train, y_train, X_test):
  X_train = np.array(X_train)
  y_train = np.array(y_train)
  X_test = np.array(X_test)

  classes, counts = np.unique(y_train, return_counts=True)
  prior = counts / len(y_train)
  thetas = []

  for c in classes:
    X_c = X_train[y_train == c]
    feature_count = X_c.sum(axis=0)
    theta = (feature_count + 1) / (X_c.shape[0] + 2)
    thetas.append(theta)
  
  predictions=[]
  for x in X_test:
    scores = []

    for i,c in enumerate(classes):
      theta = thetas[i]
      log_prior = np.log(prior[i])
      log_likelihood = np.sum(x * np.log(theta) + (1-x) * np.log(1 - theta))

      scores.append(log_prior + log_likelihood)
    
    predictions.append(scores)
  
  return np.array(predictions)