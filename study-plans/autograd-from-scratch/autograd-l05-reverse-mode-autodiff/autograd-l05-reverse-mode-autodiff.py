import numpy as np

def reverse_mode_autodiff(leaves, operations, output_id):
    values = {leaf["id"]: np.float64(leaf["value"]) for leaf in leaves}
    grads = {}
    ops = {op["id"]: op for op in operations}
    order = []

    def forward(node):
        if node in values:
            return values[node]

        op = ops[node]
        parents = op["parents"]
        x = [forward(p) for p in parents]

        if op["op"] == "add":
            values[node] = np.float64(x[0] + x[1])
        elif op["op"] == "mul":
            values[node] = np.float64(x[0] * x[1])
        else:
            values[node] = np.float64(np.tanh(x[0]))

        order.append(node)
        return values[node]

    result = forward(output_id)
    grads[output_id] = np.float64(1.0)

    for node in reversed(order):
        op = ops[node]
        parents = op["parents"]
        grad = grads[node]

        if op["op"] == "add":
            grads[parents[0]] = grads.get(parents[0], 0.0) + grad
            grads[parents[1]] = grads.get(parents[1], 0.0) + grad

        elif op["op"] == "mul":
            grads[parents[0]] = grads.get(parents[0], 0.0) + grad * values[parents[1]]
            grads[parents[1]] = grads.get(parents[1], 0.0) + grad * values[parents[0]]

        else:
            grads[parents[0]] = grads.get(parents[0], 0.0) + grad * (1.0 - values[node] ** 2)

    leaf_grads = {
        leaf["id"]: np.float64(grads[leaf["id"]])
        for leaf in leaves
        if leaf["id"] in grads
    }

    return np.float64(result), leaf_grads
