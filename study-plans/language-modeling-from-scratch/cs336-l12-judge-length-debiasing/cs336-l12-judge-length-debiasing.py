import torch

def judge_length_debiasing(
    num_models: int,
    model_a: torch.Tensor,
    model_b: torch.Tensor,
    length_differences: torch.Tensor,
    outcomes: torch.Tensor,
    steps: int,
    learning_rate: int | float,
) -> dict:

    device = outcomes.device
    dtype = torch.float64

    a = model_a
    b = model_b
    d = length_differences.to(dtype=dtype)
    y = outcomes.to(dtype=dtype)

    M = y.numel()

    # Initialize parameters
    utilities = torch.zeros(
        num_models, dtype=dtype, device=device
    )
    beta = torch.zeros((), dtype=dtype, device=device)

    # Full-batch gradient descent
    if M > 0:
        for _ in range(steps):

            # Predictions using current parameters
            logits = utilities[a] - utilities[b] + beta * d
            probabilities = torch.sigmoid(logits)

            # Gradient of mean binary cross-entropy
            residuals = (probabilities - y) / M

            # Utility gradients
            grad_u = torch.zeros_like(utilities)

            grad_u.index_add_(0, a, residuals)
            grad_u.index_add_(0, b, -residuals)

            # Length coefficient gradient
            grad_beta = torch.sum(residuals * d)

            # Update both parameters simultaneously
            utilities = utilities - learning_rate * grad_u
            beta = beta - learning_rate * grad_beta

            # Center utilities
            utilities = utilities - utilities.mean()

    # Evaluate without length bias
    if M > 0:
        debiased_probabilities = torch.sigmoid(
            utilities[a] - utilities[b]
        )
    else:
        debiased_probabilities = torch.empty(
            0, dtype=dtype, device=device
        )

    # Calculate individual model win rates
    win_sums = torch.zeros_like(utilities)
    counts = torch.zeros_like(utilities)

    if M > 0:
        win_sums.index_add_(
            0, a, debiased_probabilities
        )
        win_sums.index_add_(
            0, b, 1.0 - debiased_probabilities
        )

        ones = torch.ones(M, dtype=dtype, device=device)

        counts.index_add_(0, a, ones)
        counts.index_add_(0, b, ones)

    model_win_rates = torch.where(
        counts > 0,
        win_sums / counts.clamp(min=1.0),
        torch.full_like(counts, 0.5)
    )

    return {
        "length_coefficient": beta.item(),
        "debiased_probabilities": debiased_probabilities,
        "model_win_rates": model_win_rates
    }
