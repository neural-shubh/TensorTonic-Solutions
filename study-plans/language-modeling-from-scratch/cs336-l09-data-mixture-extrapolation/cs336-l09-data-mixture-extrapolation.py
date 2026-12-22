import torch
import math

def data_mixture_extrapolation(
    mixture_names: list[str],
    data_sizes: torch.Tensor,
    losses: torch.Tensor,
    target_size: int | float,
    floor_candidates: torch.Tensor,
) -> dict:
    """
    Returns a dict: fits (list), target_predictions (tensor),
    winning_mixture, winning_index.
    """

    device = data_sizes.device
    dtype = torch.float64

    sizes = data_sizes.to(dtype=dtype)
    observed_losses = losses.to(dtype=dtype)
    floors = floor_candidates.to(dtype=dtype)

    log_sizes = torch.log(sizes)
    target = torch.tensor(
        target_size, dtype=dtype, device=device
    )

    fits = []
    predictions = []

    for i, name in enumerate(mixture_names):
        x = log_sizes[i]
        y_loss = observed_losses[i]

        best_fit = None
        best_rmse = float("inf")
        best_prediction = None

        # Try every candidate loss floor
        for floor_tensor in floors:
            floor = floor_tensor.item()

            # Floor must be strictly below every observed loss
            if not torch.all(y_loss > floor_tensor):
                continue

            # Transform the power law into log space
            y = torch.log(y_loss - floor_tensor)

            # log(L - E) = log(A) - alpha * log(D)
            X = torch.stack(
                [torch.ones_like(x), x], dim=1
            )

            solution = torch.linalg.lstsq(X, y).solution

            intercept = solution[0]
            slope = solution[1]

            coefficient = torch.exp(intercept)
            exponent = -slope

            A = coefficient.item()
            alpha = exponent.item()

            # Require positive finite coefficient and exponent
            if not (
                math.isfinite(A)
                and math.isfinite(alpha)
                and A > 0
                and alpha > 0
            ):
                continue

            # Predict losses on the original scale
            predicted = (
                floor_tensor + coefficient * sizes[i].pow(-exponent)
            )

            rmse = torch.sqrt(
                torch.mean((predicted - y_loss) ** 2)
            ).item()

            # Keep the first candidate when RMSEs tie
            if rmse < best_rmse:
                best_rmse = rmse

                best_fit = {
                    "name": name,
                    "floor": float(floor),
                    "coefficient": float(A),
                    "exponent": float(alpha),
                    "rmse": float(rmse),
                }

                best_prediction = (
                    floor_tensor + coefficient * target.pow(-exponent)
                )

        fits.append(best_fit)
        predictions.append(best_prediction)

    # Preserve mixture order
    target_predictions = torch.stack(predictions).to(
        dtype=torch.float64, device=device
    )

    # Find minimum prediction
    minimum = torch.min(target_predictions)

    # Account for floating-point roundoff in ties
    tolerance = (
        64 * torch.finfo(torch.float64).eps * torch.abs(minimum)
    )

    tied = torch.abs(target_predictions - minimum) <= tolerance

    # First mixture wins ties
    winning_index = torch.nonzero(tied, as_tuple=True)[0][0].item()

    return {
        "fits": fits,
        "target_predictions": target_predictions,
        "winning_mixture": mixture_names[winning_index],
        "winning_index": int(winning_index),
    }
