import torch

def isoflop_optimal_frontier(
    compute_budgets: torch.Tensor,
    parameter_counts: torch.Tensor,
    terminal_losses: torch.Tensor
) -> dict:
    """
    Returns a dict: optima (list of dicts),
    frontier_scale, frontier_exponent.
    """

    device = compute_budgets.device
    dtype = torch.float64

    C = compute_budgets.to(dtype=dtype)
    N = parameter_counts.to(dtype=dtype)
    L = terminal_losses.to(dtype=dtype)

    optima = []
    optimal_parameters = []

    # Recover the optimum for each compute budget
    for i in range(C.shape[0]):

        x = torch.log(N[i])
        y = L[i]

        # Quadratic: L = a*x^2 + b*x + c
        X = torch.stack(
            [x ** 2, x, torch.ones_like(x)],
            dim=1
        )

        coefficients = torch.linalg.lstsq(X, y).solution

        a, b, c = coefficients.unbind()

        # Find the quadratic minimum
        x_star = -b / (2.0 * a)

        parameters = torch.exp(x_star)

        # Evaluate loss at the minimum
        minimum_loss = (
            a * x_star ** 2 + b * x_star + c
        )

        # Compute optimal training tokens
        tokens = C[i] / (6.0 * parameters)

        optimal_parameters.append(parameters)

        optima.append({
            "compute": float(C[i].item()),
            "parameters": float(parameters.item()),
            "tokens": float(tokens.item()),
            "loss": float(minimum_loss.item())
        })

    # Fit frontier: log(N_opt) = log(k) + alpha*log(C)
    log_compute = torch.log(C)
    log_parameters = torch.log(
        torch.stack(optimal_parameters)
    )

    X_frontier = torch.stack(
        [
            torch.ones_like(log_compute),
            log_compute
        ],
        dim=1
    )

    frontier_coefficients = torch.linalg.lstsq(
        X_frontier,
        log_parameters
    ).solution

    log_scale, exponent = frontier_coefficients.unbind()

    frontier_scale = torch.exp(log_scale)

    return {
        "optima": optima,
        "frontier_scale": float(frontier_scale.item()),
        "frontier_exponent": float(exponent.item())
    }
