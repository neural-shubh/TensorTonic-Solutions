import numpy as np

def mean_average_precision(y_true_list, y_score_list, k=None):

    ap_per_query = []

    if len(y_true_list) == 0:
        return {
            "map_value": 0.0,
            "ap_per_query": []
        }

    for y_true, y_score in zip(y_true_list, y_score_list):
        y_true = np.array(y_true)
        y_score = np.array(y_score)

        order = np.argsort(y_score)[::-1]
        y_true_redorder = y_true[order]

        if k is not None:
            y_true_redorder = y_true_redorder[:k]

        cumulative = np.cumsum(y_true_redorder)

        precision = cumulative / np.arange(1, len(y_true_redorder) + 1)

        relevant_pre = precision[y_true_redorder == 1]

        if np.sum(y_true) == 0:
            ap = 0.0
        else:
            ap = np.sum(relevant_pre) / np.sum(y_true)

        ap_per_query.append(ap)

    map_value = np.mean(ap_per_query)

    return {
        "map_value": map_value,
        "ap_per_query": ap_per_query
    }