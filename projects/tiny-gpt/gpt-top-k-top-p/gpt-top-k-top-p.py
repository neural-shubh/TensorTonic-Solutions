import torch
import torch.nn.functional as F


def filter_logits(
    logits: torch.Tensor, temperature: float, top_k: int, top_p: float
) -> torch.Tensor:
    """
    Returns next-token probabilities after temperature, top-k and top-p, renormalized to sum to 1.
    """
    was_1d = logits.ndim == 1
    if was_1d:
        logits = logits.unsqueeze(0)  # (1, vocab_size)

    logits = logits.float()
    vocab_size = logits.size(-1)

    # 1. Temperature scaling (handle temperature == 0 / greedy edge case safely)
    if temperature <= 0:
        probs = torch.zeros_like(logits)
        greedy_idx = logits.argmax(dim=-1, keepdim=True)
        probs.scatter_(-1, greedy_idx, 1.0)
        return probs.squeeze(0) if was_1d else probs

    scaled_logits = logits / temperature

    # 2. Top-k filtering
    if top_k is not None and 0 < top_k < vocab_size:
        top_k_values, _ = torch.topk(scaled_logits, top_k, dim=-1)
        kth_threshold = top_k_values[:, -1].unsqueeze(-1)
        scaled_logits = scaled_logits.masked_fill(
            scaled_logits < kth_threshold, float("-inf")
        )

    # Convert to probabilities after temperature & top-k
    probs = F.softmax(scaled_logits, dim=-1)

    # 3. Top-p (nucleus) filtering
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Keep tokens needed to reach top_p; mask out tokens strictly past the cutoff
        sorted_remove = cumulative_probs > top_p
        # Shift right so the first token that crosses top_p is kept
        sorted_remove[:, 1:] = sorted_remove[:, :-1].clone()
        sorted_remove[:, 0] = False

        # Scatter mask back to original vocabulary order
        remove_mask = torch.zeros_like(sorted_remove, dtype=torch.bool)
        remove_mask.scatter_(-1, sorted_indices, sorted_remove)
        probs = probs.masked_fill(remove_mask, 0.0)

    # 4. Renormalize so probabilities sum to 1
    prob_sum = probs.sum(dim=-1, keepdim=True)
    probs = torch.where(
        prob_sum > 0,
        probs / prob_sum.clamp_min(1e-12),
        torch.full_like(probs, 1.0 / vocab_size),
    )

    return probs.squeeze(0) if was_1d else probs