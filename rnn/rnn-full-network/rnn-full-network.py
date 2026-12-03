import torch

def vanilla_rnn(X, h_0, W_xh, W_hh, W_hy, b_h, b_y):

    hidden = h_0
    outputs = []

    for t in range(X.shape[1]):

        x_t = X[:, t, :]

        hidden = torch.tanh(
            x_t @ W_xh.T +
            hidden @ W_hh.T +
            b_h
        )

        output = hidden @ W_hy.T + b_y
        outputs.append(output)

    outputs = torch.stack(outputs, dim=1)

    return {
        "outputs": outputs,
        "final_hidden_state": hidden
    }