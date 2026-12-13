import torch

def bert_fine_tuning_step(hidden_states: torch.Tensor, labels: torch.Tensor, classifier_W: torch.Tensor, classifier_b: torch.Tensor, learning_rate: float) -> dict:
  cls_state = hidden_states[:, 0, :]
  B = hidden_states.shape[0]

  logits = cls_state @ classifier_W + classifier_b

  log_prob = torch.log_softmax(logits, dim=-1)
  probs = torch.exp(log_prob)

  loss = -log_prob[torch.arange(B), labels].mean()

  one_hot = torch.nn.functional.one_hot(
      labels, num_classes=classifier_W.shape[1]
  ).to(dtype=hidden_states.dtype)

  G = (probs - one_hot) / B

  grad_w = cls_state.T @ G
  grad_b = G.sum(dim=0)

  new_classifier_W = classifier_W - learning_rate * grad_w
  new_classifier_b = classifier_b - learning_rate * grad_b

  return {
        "new_classifier_W": new_classifier_W,
        "new_classifier_b": new_classifier_b,
        "loss": loss
    }