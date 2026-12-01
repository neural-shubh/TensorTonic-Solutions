import numpy as np
from collections import Counter

def tfidf_vectorizer(documents):

  tokens = [doc.lower().split() for doc in documents]
  all_words = [word for doc in tokens for word in doc]
  vocab = sorted(set(all_words))

  doc_freq = Counter()
  for doc in tokens:
    doc_freq.update(set(doc))


  word_to_col = {word: idx for idx, word in enumerate(vocab)}
  tfidf_matrix = np.zeros((len(documents), len(vocab)))

  for i, doc in enumerate(tokens):
    counts = Counter(doc)
    total_words = len(doc)

    for word, count in counts.items():
        col = word_to_col[word]
        tf = counts[word] / total_words
        idf = np.log(len(documents) / doc_freq[word])
        tfidf_matrix[i, col] = tf * idf

  return {
      "tfidf_matrix": tfidf_matrix,
      "vocabulary": vocab
  }