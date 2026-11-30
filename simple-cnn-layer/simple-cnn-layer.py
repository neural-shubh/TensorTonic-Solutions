import numpy as np

def conv2d(x, W, b):
    N, Cin, H, Width = x.shape
    Cout, _, Kh, Kw = W.shape

    H_out = H - Kh + 1
    W_out = Width - Kw + 1

    output = np.zeros((N, Cout, H_out, W_out), dtype=float)

    for n in range(N):
        for c in range(Cout):
            for i in range(H_out):
                for j in range(W_out):
                    patch = x[n, :, i:i+Kh, j:j+Kw]

                    conv = np.sum(patch * W[c])
                    output[n, c, i, j] = conv + b[c]

    return output