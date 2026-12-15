import numpy as np

def info_nce_loss(Z1, Z2, temperature):
    Z1 = np.asarray(Z1, dtype=np.float64)
    Z2 = np.asarray(Z2, dtype=np.float64)

    logits = (Z1 @ Z2.T) / temperature

    logits = logits - np.max(logits, axis=1, keepdims=True)

    log_sum_exp = np.log(np.sum(np.exp(logits), axis=1))

    positive = np.diag(logits)

    loss = np.mean(log_sum_exp - positive)

    return float(loss)
