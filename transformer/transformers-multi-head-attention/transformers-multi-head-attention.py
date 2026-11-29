import numpy as np

def softmax(x, axis=-1):
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / np.sum(e_x, axis=axis, keepdims=True)


def multi_head_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray,
                        w_Q: np.ndarray, w_K: np.ndarray, w_V: np.ndarray,
                        w_O: np.ndarray, num_heads: int) -> np.ndarray:
    
    embed_dim = Q.shape[-1]
    head_dim = embed_dim // num_heads
    
    batch_size, seq_len, _ = Q.shape

    Q = Q @ w_Q
    K = K @ w_K
    V = V @ w_V

    Q = Q.reshape(batch_size, seq_len, num_heads, head_dim)
    K = K.reshape(batch_size, seq_len, num_heads, head_dim)
    V = V.reshape(batch_size, seq_len, num_heads, head_dim)

    Q = Q.transpose(0, 2, 1, 3)
    K = K.transpose(0, 2, 1, 3)
    V = V.transpose(0, 2, 1, 3)

    score = Q @ K.transpose(0, 1, 3, 2) / np.sqrt(head_dim)
    weights = softmax(score)
    outputs = weights @ V

    concatenate_heads = outputs.transpose(0, 2, 1, 3)
    concatenate_heads = concatenate_heads.reshape(batch_size, seq_len, embed_dim)

    output = concatenate_heads @ w_O

    return output