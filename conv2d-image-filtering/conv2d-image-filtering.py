def conv2d(image, kernel, stride, padding):
    H = len(image)
    W = len(image[0])

    KH = len(kernel)
    KW = len(kernel[0])

    H_out = (H + 2 * padding - KH) // stride + 1
    W_out = (W + 2 * padding - KW) // stride + 1

    output = [[0 for _ in range(W_out)] for _ in range(H_out)]

    padded_H = H + 2 * padding
    padded_W = W + 2 * padding

    image_paded = [[0 for _ in range(padded_W)] for _ in range(padded_H)]

    for i in range(H):
        for j in range(W):
            image_paded[i + padding][j + padding] = image[i][j]

    for i in range(H_out):
        for j in range(W_out):
            total = 0

            row = i * stride
            col = j * stride

            for m in range(KH):
                for n in range(KW):
                    total += image_paded[row + m][col + n] * kernel[m][n]

            output[i][j] = total

    return output
