import numpy as np

def bigram_probabilities(tokens):
    vocab = sorted(set(tokens))
    V = len(vocab)

    vocab_dict = {token: idx for idx, token in enumerate(vocab)}

    counts = np.zeros((V, V), dtype=int)

    for i in range(len(tokens) - 1):
        current = tokens[i]
        next_token = tokens[i + 1]

        row = vocab_dict[current]
        col = vocab_dict[next_token]

        counts[row, col] += 1

    row_sums = counts.sum(axis=1, keepdims=True)

    probabilities = (counts + 1) / (row_sums + V)

    return {
        "vocab": vocab,
        "counts": counts,
        "probabilities": probabilities
    }