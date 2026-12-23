import torch
import math

def pairwise_elo_fit(
    num_models: int,
    model_a: torch.Tensor,
    model_b: torch.Tensor,
    outcomes: torch.Tensor,
    steps: int,
    learning_rate: int | float,
) -> dict:

    device = outcomes.device
    dtype = torch.float64

    a = model_a
    b = model_b
    y = outcomes.to(dtype=dtype)

    M = len(y)

    # Initialize ratings
    ratings = torch.zeros(
        num_models, dtype=dtype, device=device
    )

    # Gradient descent / ascent updates
    if M > 0:
        scale = math.log(10) / (400.0 * M)

        for _ in range(steps):

            # Calculate pairwise probabilities
            ra = ratings[a]
            rb = ratings[b]

            probabilities = torch.sigmoid(
                (ra - rb) * (math.log(10) / 400.0)
            )

            # Calculate residuals
            residuals = (y - probabilities) * scale

            # Accumulate gradients
            grad = torch.zeros_like(ratings)

            grad.index_add_(0, a, residuals)
            grad.index_add_(0, b, -residuals)

            # Simultaneous update
            ratings = ratings + learning_rate * grad

            # Center ratings
            ratings = ratings - ratings.mean()

    # Final fitted probabilities
    if M > 0:
        fitted_probabilities = torch.sigmoid(
            (ratings[a] - ratings[b]) *
            (math.log(10) / 400.0)
        )
    else:
        fitted_probabilities = torch.empty(
            0, dtype=dtype, device=device
        )

    # Rank models: descending rating, lower index on ties
    rating_list = ratings.tolist()

    rankings = torch.tensor(
        sorted(
            range(num_models),
            key=lambda i: (-rating_list[i], i)
        ),
        dtype=torch.int64,
        device=device
    )

    # Build undirected comparison graph
    adjacency = [[] for _ in range(num_models)]

    for u, v in zip(a.tolist(), b.tolist()):
        adjacency[u].append(v)
        adjacency[v].append(u)

    # Find connected components
    component_ids = [-1] * num_models
    component = 0

    for start in range(num_models):

        if component_ids[start] != -1:
            continue

        stack = [start]
        component_ids[start] = component

        while stack:
            node = stack.pop()

            for neighbor in adjacency[node]:
                if component_ids[neighbor] == -1:
                    component_ids[neighbor] = component
                    stack.append(neighbor)

        component += 1

    component_ids = torch.tensor(
        component_ids,
        dtype=torch.int64,
        device=device
    )

    return {
        "ratings": ratings,
        "rankings": rankings,
        "fitted_probabilities": fitted_probabilities,
        "component_ids": component_ids,
        "connected": component == 1
    }
