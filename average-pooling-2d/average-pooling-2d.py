def average_pooling_2d(X, pool_size):
    row = len(X)
    col = len(X[0])

    out_h = row // pool_size
    out_w = col // pool_size

    result = []

    for i in range(out_h):
        out_row = []

        for j in range(out_w):
            pool = []

            for r in range(pool_size):
                for c in range(pool_size):
                    elements = X[i * pool_size + r][j * pool_size + c]
                    pool.append(elements)

            avg = sum(pool) / (pool_size ** 2)
            out_row.append(avg)

        result.append(out_row)

    return result
