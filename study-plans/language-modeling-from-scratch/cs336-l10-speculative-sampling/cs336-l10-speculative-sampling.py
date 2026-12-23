import torch

def speculative_sampling(
    draft_tokens: torch.Tensor,
    draft_probabilities: torch.Tensor,
    target_probabilities: torch.Tensor,
    acceptance_random_values: torch.Tensor,
    residual_random_value: int | float,
) -> dict:

    dtype = torch.float64
    device = draft_tokens.device

    draft = draft_probabilities.to(dtype=dtype)
    target = target_probabilities.to(dtype=dtype)
    random_values = acceptance_random_values.to(dtype=dtype)

    output = []
    accepted_count = 0
    rejected_at = None

    for i in range(draft_tokens.numel()):
        token = int(draft_tokens[i].item())

        q = draft[i, token]
        p = target[i, token]

        if q.item() == 0:
            acceptance_prob = 1.0 if p.item() > 0 else 0.0
        else:
            acceptance_prob = min(1.0, (p / q).item())

        if random_values[i].item() < acceptance_prob:
            output.append(token)
            accepted_count += 1

        else:
            rejected_at = i

            residual = torch.clamp(
                target[i] - draft[i], min=0.0
            )

            residual = residual / residual.sum()

            cumulative = torch.cumsum(residual, dim=0)

            r = torch.tensor(
                residual_random_value,
                dtype=dtype,
                device=device
            )

            replacement = torch.searchsorted(
                cumulative.contiguous(),
                r,
                right=True
            ).item()

            if replacement >= residual.numel():
                replacement = torch.nonzero(
                    residual > 0,
                    as_tuple=True
                )[0][-1].item()

            output.append(replacement)
            break

    return {
        "tokens": torch.tensor(
            output, dtype=torch.int64, device=device
        ),
        "accepted_count": accepted_count,
        "rejected_at": rejected_at
    }
