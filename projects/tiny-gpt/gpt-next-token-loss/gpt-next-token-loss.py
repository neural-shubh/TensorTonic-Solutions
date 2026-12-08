import torch

def next_token_loss(logits: torch.Tensor, targets: torch.Tensor) -> float:
    vocab_size = logits.shape[-1]
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, vocab_size),
        targets.reshape(-1),
        ignore_index=-1,
    )
    return loss.item()