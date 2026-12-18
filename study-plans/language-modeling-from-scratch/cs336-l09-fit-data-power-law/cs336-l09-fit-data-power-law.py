import torch

def fit_data_power_law(data_sizes, losses, target_sizes, floor_candidates):
    x = torch.log(data_sizes)
    
    best_rmse = float("inf")
    best_result = None

    for floor in floor_candidates:
        if not torch.all(losses > floor):
            continue

        y = torch.log(losses - floor)

        A = torch.stack([torch.ones_like(x), x], dim=1)

        solution = torch.linalg.lstsq(A, y).solution

        a = solution[0]
        b = solution[1]

        coefficient = torch.exp(a)
        exponent = -b

        if not torch.isfinite(coefficient) or not torch.isfinite(exponent):
            continue

        if coefficient <= 0 or exponent <= 0:
            continue

        predictions = floor + coefficient * torch.pow(
            target_sizes, -exponent
        )

        fitted = floor + coefficient * torch.pow(
            data_sizes, -exponent
        )

        rmse = torch.sqrt(torch.mean((fitted - losses) ** 2))
        rmse_value = rmse.item()

        if not torch.isfinite(rmse):
            continue

        if rmse_value < best_rmse:
            best_rmse = rmse_value

            best_result = {
                "floor": float(floor.item()),
                "coefficient": float(coefficient.item()),
                "exponent": float(exponent.item()),
                "predictions": predictions.to(torch.float64),
                "rmse": float(rmse_value)
            }

    return best_result
