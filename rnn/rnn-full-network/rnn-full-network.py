import torch

def vanilla_rnn(x, h_0, w_xh, w_hh, w_hy, b_h, b_y):
  hidden = h_0

  seq_len = x.shape[1]
  outputs = []

  for i in range(seq_len):
    x_t = x[:, i, :]
    hidden_new = torch.tanh(x_t @ w_xh.T + hidden @ w_hh.T + b_h)
    output = hidden_new @ w_hy.T + b_y
    outputs.append(output)
    hidden = hidden_new

  outputs = torch.stack(outputs, dim=1)

  return {
      "outputs": outputs,
      "final_hidden_state": hidden
  }