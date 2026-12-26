import numpy as np

def roc_curve(y_true: list, y_score: list) -> dict:
  y_true = np.asarray(y_true)
  y_score = np.asarray(y_score)

  order = np.argsort(-y_score, kind="stable")
  y_true = y_true[order]
  y_score = y_score[order]

  tp = np.cumsum(y_true)
  fp = np.cumsum(1 - y_true)

  idx = np.where(np.diff(y_score))[0]
  idx = np.append(idx, len(y_score) - 1)

  positives = np.sum(y_true)
  negatives = len(y_true) - positives

  tpr = np.concatenate(([0.0], tp[idx] / positives))
  fpr = np.concatenate(([0.0], fp[idx] / negatives))
  thresholds = np.concatenate(([np.inf], y_score[idx]))

  return{
      "tpr": tpr,
      "fpr": fpr,
      "thresholds": thresholds
  }