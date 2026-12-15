import torch

def clipped_grpo_surrogate(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    token_mask: torch.Tensor,
    clip_epsilon: int | float = 0.2,
) -> dict:

    log_ratio = new_log_probs - old_log_probs
    log_ratio = torch.clamp(log_ratio, -60.0, 60.0)
    ratios = torch.exp(log_ratio)

    clipped_ratios = torch.clamp(
        ratios,
        1.0 - clip_epsilon,
        1.0 + clip_epsilon
    )

    advantages = advantages.unsqueeze(1)

    surrogate1 = ratios * advantages
    surrogate2 = clipped_ratios * advantages

    surrogate = torch.minimum(surrogate1, surrogate2)

    mask = token_mask.to(dtype=new_log_probs.dtype)
    masked_surrogate = surrogate * mask

    token_counts = mask.sum(dim=1)
    per_sequence_surrogate = (
        masked_surrogate.sum(dim=1) /
        token_counts.clamp(min=1)
    )

    total_tokens = token_counts.sum()

    loss = -masked_surrogate.sum() / total_tokens.clamp(min=1)

    clipped = (
        (ratios < 1.0 - clip_epsilon) |
        (ratios > 1.0 + clip_epsilon)
    )

    clipped_fraction = (
        (clipped.to(new_log_probs.dtype) * mask).sum()
        / total_tokens.clamp(min=1)
    )

    return {
        "loss": loss,
        "clipped_fraction": clipped_fraction,
        "per_sequence_surrogate": per_sequence_surrogate
    }
