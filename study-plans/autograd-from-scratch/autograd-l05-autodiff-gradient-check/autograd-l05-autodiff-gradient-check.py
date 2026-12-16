import numpy as np

def autodiff_gradient_check(leaves: list, operations: list, output_id: str, h: float) -> tuple:
    values = {leaf["id"]: np.float64(leaf["value"]) for leaf in leaves}
    op_by_id = {op["id"]: op for op in operations}

    cache = dict(values)
    topo_order = []
    reachable_leaves = []
    visited = set()

    def evaluate(node_id):
        if node_id in cache:
            return cache[node_id]

        op = op_by_id[node_id]
        parents = op["parents"]

        parent_values = [evaluate(p) for p in parents]

        if op["op"] == "add":
            result = parent_values[0] + parent_values[1]

        elif op["op"] == "mul":
            result = parent_values[0] * parent_values[1]

        elif op["op"] == "tanh":
            result = np.tanh(parent_values[0])

        cache[node_id] = np.float64(result)
        topo_order.append(node_id)

        return cache[node_id]

    def find_leaves(node_id):
        if node_id in visited:
            return

        visited.add(node_id)

        if node_id in values:
            reachable_leaves.append(node_id)
            return

        for parent in op_by_id[node_id]["parents"]:
            find_leaves(parent)

    original_output = np.float64(evaluate(output_id))
    find_leaves(output_id)

    grads = {output_id: np.float64(1.0)}

    for node_id in reversed(topo_order):
        op = op_by_id[node_id]
        parents = op["parents"]
        g = grads[node_id]

        if op["op"] == "add":
            for p in parents:
                grads[p] = grads.get(p, 0.0) + g

        elif op["op"] == "mul":
            p0, p1 = parents

            grads[p0] = grads.get(p0, 0.0) + g * cache[p1]
            grads[p1] = grads.get(p1, 0.0) + g * cache[p0]

        elif op["op"] == "tanh":
            p = parents[0]
            t = cache[node_id]

            grads[p] = grads.get(p, 0.0) + g * (1.0 - t * t)

    analytic = {
        leaf_id: np.float64(grads[leaf_id])
        for leaf_id in reachable_leaves
    }

    numerical = {}

    for leaf_id in reachable_leaves:
        new_values = dict(values)
        new_values[leaf_id] += np.float64(h)

        new_cache = dict(new_values)

        def forward(node_id):
            if node_id in new_cache:
                return new_cache[node_id]

            op = op_by_id[node_id]
            parents = op["parents"]

            parent_values = [forward(p) for p in parents]

            if op["op"] == "add":
                result = parent_values[0] + parent_values[1]

            elif op["op"] == "mul":
                result = parent_values[0] * parent_values[1]

            elif op["op"] == "tanh":
                result = np.tanh(parent_values[0])

            new_cache[node_id] = np.float64(result)
            return new_cache[node_id]

        perturbed_output = forward(output_id)

        numerical[leaf_id] = np.float64(
            (perturbed_output - original_output) / h
        )

    max_error = np.float64(
        max(abs(analytic[k] - numerical[k]) for k in reachable_leaves)
    )

    return analytic, numerical, max_error
