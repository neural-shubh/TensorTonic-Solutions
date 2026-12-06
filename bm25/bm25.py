import math
from collections import Counter
import numpy as np


def bm25_score(
    query_tokens: list[str],
    docs: list[list[str]],
    k1: float = 1.2,
    b: float = 0.75,
) -> np.ndarray:
    """
    Returns a NumPy array with one BM25 score per document.
    """
    n_docs = len(docs)
    scores = np.zeros(n_docs, dtype=np.float64)
    if n_docs == 0 or not query_tokens:
        return scores

    doc_freqs = [Counter(doc) for doc in docs]
    doc_lens = np.array([len(doc) for doc in docs], dtype=np.float64)
    avgdl = doc_lens.mean() if doc_lens.mean() > 0 else 1.0

    df = Counter()
    for freqs in doc_freqs:
        for term in set(query_tokens):
            if freqs[term] > 0:
                df[term] += 1

    for term in set(query_tokens):
        term_df = df[term]
        if term_df == 0:
            continue

        idf = math.log(1.0 + (n_docs - term_df + 0.5) / (term_df + 0.5))

        tf = np.array([freqs[term] for freqs in doc_freqs], dtype=np.float64)
        denom = tf + k1 * (1.0 - b + b * (doc_lens / avgdl))
        scores += idf * ((tf * (k1 + 1.0)) / denom)

    return scores