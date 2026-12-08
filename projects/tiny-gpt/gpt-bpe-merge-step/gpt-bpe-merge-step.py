from collections import Counter


def merge_most_frequent(ids: list, new_id: int) -> tuple:
    if len(ids) < 2:
        return None, list(ids)

    # 1. Count adjacent pairs
    counts = Counter(zip(ids, ids[1:]))

    best_pair = max(counts, key=counts.get)

    new_ids = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == best_pair:
            new_ids.append(new_id)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1

    return best_pair, new_ids