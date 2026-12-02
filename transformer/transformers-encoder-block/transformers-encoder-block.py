import torch
import torch.nn.functional as F
import math


def layer_norm(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:

    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)

    x_norm = (x - mean) / torch.sqrt(var + eps)

    return gamma * x_norm + beta


def multi_head_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                         W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor,
                         W_o: torch.Tensor, num_heads: int) -> torch.Tensor:

    embed_dim = Q.shape[-1]
    head_dim = embed_dim // num_heads

    batch_size, seq_len, _ = Q.shape

    Q = Q @ W_q
    K = K @ W_k
    V = V @ W_v

    Q = Q.reshape(batch_size, seq_len, num_heads, head_dim)
    K = K.reshape(batch_size, seq_len, num_heads, head_dim)
    V = V.reshape(batch_size, seq_len, num_heads, head_dim)

    Q = Q.transpose(1, 2)
    K = K.transpose(1, 2)
    V = V.transpose(1, 2)

    scores = Q @ K.transpose(-2, -1) / math.sqrt(head_dim)

    weights = F.softmax(scores, dim=-1)

    outputs = weights @ V

    concatenate_heads = outputs.transpose(1, 2)
    concatenate_heads = concatenate_heads.reshape(batch_size, seq_len, embed_dim)

    output = concatenate_heads @ W_o

    return output


def feed_forward(x: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor,
                 W2: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:

    hidden = F.relu(x @ W1 + b1)

    return hidden @ W2 + b2


def encoder_block(x: torch.Tensor, W_q: torch.Tensor, W_k: torch.Tensor,
                  W_v: torch.Tensor, W_o: torch.Tensor,
                  W1: torch.Tensor, b1: torch.Tensor,
                  W2: torch.Tensor, b2: torch.Tensor,
                  gamma1: torch.Tensor, beta1: torch.Tensor,
                  gamma2: torch.Tensor, beta2: torch.Tensor,
                  num_heads: int) -> torch.Tensor:

    mha = multi_head_attention(x, x, x, W_q, W_k, W_v, W_o, num_heads)

    z = layer_norm(x + mha, gamma1, beta1)

    ff = feed_forward(z, W1, b1, W2, b2)

    ln2 = layer_norm(z + ff, gamma2, beta2)

    return ln2
