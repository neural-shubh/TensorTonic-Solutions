import torch

def resnet_forward(x, conv1, W1_b1, W2_b1, W1_b2, W2_b2, Ws_b2, fc):

    def batch_norm(v):
        mean = v.mean(dim=0)
        var = ((v - mean) ** 2).mean(dim=0)
        return (v - mean) / torch.sqrt(var + 1e-5)

    h = x @ conv1
    h = batch_norm(h)
    h = torch.relu(h)

    residual = h

    h1 = h @ W1_b1
    h1 = batch_norm(h1)
    h1 = torch.relu(h1)

    h1 = h1 @ W2_b1
    h1 = batch_norm(h1)

    h = torch.relu(h1 + residual)

    residual = h @ Ws_b2
    residual = batch_norm(residual)

    h1 = h @ W1_b2
    h1 = batch_norm(h1)
    h1 = torch.relu(h1)

    h1 = h1 @ W2_b2
    h1 = batch_norm(h1)

    h = torch.relu(h1 + residual)

    return h @ fc
