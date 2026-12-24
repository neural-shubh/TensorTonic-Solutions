import torch
import torch.nn.functional as F

def alpha_go_residual_block(x, conv1_weight, scale1, shift1,
                           conv2_weight, scale2, shift2, epsilon):

    x = x.float()
    w1 = conv1_weight.float()
    w2 = conv2_weight.float()

    def bn(z, scale, shift):
        mean = z.mean(dim=(0, 2, 3), keepdim=True)
        var = z.var(dim=(0, 2, 3), unbiased=False, keepdim=True)

        return (
            (z - mean) / torch.sqrt(var + epsilon)
        ) * scale.float().view(1, -1, 1, 1) + shift.float().view(1, -1, 1, 1)

    h = F.conv2d(x, w1, padding=1)
    h = F.relu(bn(h, scale1, shift1))

    h = F.conv2d(h, w2, padding=1)
    h = bn(h, scale2, shift2)

    return F.relu(x + h).to(torch.float32)
