import torch
def neuron_backward(inputs, weights, bias, upstream_gradient):
  a = torch.sum(inputs * weights) + bias
  output = torch.tanh(a)

  delta = upstream_gradient * (1 - output.square())

  grad_inputs = delta * weights
  grad_weights = delta * inputs
  grad_bias = delta

  return output, grad_inputs, grad_weights, grad_bias
