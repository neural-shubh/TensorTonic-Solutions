import numpy as np

def shared_path_gradient_accumulation(leaves, operations, output_id):
    values = {}
    gradients = {}
    
    leaf_ids = set()

    for leaf in leaves:
        values[leaf["id"]] = np.float64(leaf["value"])
        leaf_ids.add(leaf["id"])

    op_map = {op["id"]: op for op in operations}
    order = []

    def evaluate(node):
        if node in values:
            return values[node]

        op = op_map[node]
        parents = op["parents"]

        parent_values = [evaluate(p) for p in parents]

        if op["op"] == "add":
            result = parent_values[0] + parent_values[1]

        elif op["op"] == "mul":
            result = parent_values[0] * parent_values[1]

        elif op["op"] == "tanh":
            result = np.tanh(parent_values[0])

        values[node] = np.float64(result)
        order.append(node)

        return values[node]

    evaluate(output_id)
    gradients[output_id] = np.float64(1.0)

    for node in reversed(order):
        op = op_map[node]
        parents = op["parents"]
        grad = gradients[node]

        if op["op"] == "add":
            for p in parents:
                gradients[p] = gradients.get(p, np.float64(0.0)) + grad

        elif op["op"] == "mul":
            p1, p2 = parents
            gradients[p1] = gradients.get(p1, np.float64(0.0)) + grad * values[p2]
            gradients[p2] = gradients.get(p2, np.float64(0.0)) + grad * values[p1]

        elif op["op"] == "tanh":
            p = parents[0]
            local_grad = 1.0 - values[node] ** 2
            gradients[p] = gradients.get(p, np.float64(0.0)) + grad * local_grad

    result = {}

    for leaf in leaves:
        leaf_id = leaf["id"]

        if leaf_id in gradients:
            result[leaf_id] = float(gradients[leaf_id])

    return result
