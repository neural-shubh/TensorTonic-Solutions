def topology_aware_parallel_plan(
    num_gpus: int, gpus_per_node: int, model_state_bytes: int,
    activation_bytes_per_sample: int, global_batch_size: int,
    sequence_length: int, memory_per_gpu: int, min_context_parallel: int,
) -> dict | None:

    best_score = None
    best_plan = None

    G = num_gpus
    B = global_batch_size
    S = model_state_bytes
    A = activation_bytes_per_sample

    for d in range(1, G + 1):
        if B % d != 0:
            continue

        batch_per_dp = B // d

        for c in range(min_context_parallel, sequence_length + 1):
            if sequence_length % c != 0:
                continue

            for t in range(1, gpus_per_node // c + 1):
                if t * c > gpus_per_node:
                    continue

                remaining = d * t * c

                if G % remaining != 0:
                    continue

                p = G // remaining

                # Memory per GPU
                model_memory = (S + t * p - 1) // (t * p)

                activation_memory = (
                    A * batch_per_dp + t * c - 1
                ) // (t * c)

                total_memory = model_memory + activation_memory

                if total_memory > memory_per_gpu:
                    continue

                # Communication estimates
                inter_node = (
                    2 * model_memory * (d - 1) / d
                    + activation_memory * (p - 1) / p
                )

                intra_node = (
                    2 * activation_memory *
                    ((t - 1) / t + (c - 1) / c)
                )

                # Lexicographical optimization
                score = (inter_node, intra_node, p, -d, t, c)

                if best_score is None or score < best_score:
                    best_score = score

                    best_plan = {
                        "data_parallel": int(d),
                        "tensor_parallel": int(t),
                        "pipeline_parallel": int(p),
                        "context_parallel": int(c),
                        "estimated_memory_bytes": int(total_memory),
                        "inter_node_bytes": float(inter_node),
                        "intra_node_bytes": float(intra_node)
                    }

    return best_plan
