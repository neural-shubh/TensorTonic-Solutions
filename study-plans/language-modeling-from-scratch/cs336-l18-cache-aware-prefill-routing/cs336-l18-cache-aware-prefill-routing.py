def cache_aware_prefill_routing(request_token_counts, cached_prefix_lengths, worker_ids, worker_capacities):
    assigned = [0] * len(worker_ids)
    loads = [0] * len(worker_ids)
    assignments = []

    for i, tokens in enumerate(request_token_counts):
        best = -1
        best_key = None

        for j in range(len(worker_ids)):
            if assigned[j] + tokens > worker_capacities[j]:
                continue

            cached = cached_prefix_lengths[i][j]

            key = (
                -cached,
                loads[j] + tokens - cached,
                -(worker_capacities[j] - assigned[j] - tokens),
                worker_ids[j]
            )
            if best_key is None or key < best_key:
                best_key = key
                best = j

        if best == -1:
            assignments.append(-1)
        else:
            assigned[best] += tokens
            loads[best] += tokens - cached_prefix_lengths[i][best]
            assignments.append(worker_ids[best])

    return {
        "assignments": assignments,
        "worker_uncached_loads": loads
    }