def compute_monitoring_metrics(system_type: str, y_true: list, y_pred: list) -> dict:
    """
    Returns a dictionary of monitoring metrics.
    """
    n = len(y_true)

    if system_type == "classification":
        tp = fp = fn = tn = 0

        for actual, predicted in zip(y_true, y_pred):
            if actual == 1 and predicted == 1:
                tp += 1
            elif actual == 0 and predicted == 1:
                fp += 1
            elif actual == 1 and predicted == 0:
                fn += 1
            else:
                tn += 1

        accuracy = (tp + tn) / n
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1
        }

    elif system_type == "regression":
        absolute_error = 0.0
        squared_error = 0.0

        for actual, predicted in zip(y_true, y_pred):
            error = actual - predicted
            absolute_error += abs(error)
            squared_error += error ** 2

        mae = absolute_error / n
        rmse = (squared_error / n) ** 0.5

        return {
            "mae": mae,
            "rmse": rmse
        }

    elif system_type == "ranking":
        indices = sorted(
            range(n),
            key=lambda i: y_pred[i],
            reverse=True
        )

        top_3 = indices[:3]

        relevant_total = sum(y_true)
        relevant_top_3 = sum(y_true[i] for i in top_3)

        precision_at_3 = relevant_top_3 / 3
        recall_at_3 = (
            relevant_top_3 / relevant_total
            if relevant_total else 0.0
        )

        return {
            "precision_at_3": precision_at_3,
            "recall_at_3": recall_at_3
        }
