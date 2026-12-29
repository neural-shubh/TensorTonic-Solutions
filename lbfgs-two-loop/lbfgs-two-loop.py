def lbfgs_direction(grad, s_list, y_list):
    m = len(s_list)

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    q = grad.copy()
    rho = [0.0] * m
    alpha = [0.0] * m

    for i in range(m - 1, -1, -1):
        rho[i] = 1.0 / dot(y_list[i], s_list[i])
        alpha[i] = rho[i] * dot(s_list[i], q)

        for j in range(len(q)):
            q[j] -= alpha[i] * y_list[i][j]

    gamma = dot(s_list[-1], y_list[-1]) / dot(y_list[-1], y_list[-1])
    r = [gamma * x for x in q]
    
    for i in range(m):
        beta = rho[i] * dot(y_list[i], r)
        for j in range(len(r)):
            r[j] += s_list[i][j] * (alpha[i] - beta)

    return [-x for x in r]