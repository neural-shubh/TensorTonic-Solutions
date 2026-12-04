import torch
import torch.nn.functional as F

def custom_bn(z, scale, shift, epsilon):
    mean = z.mean(dim=(0, 2, 3), keepdim=True)
    var = z.var(dim=(0, 2, 3), keepdim=True, unbiased=False)

    scale = scale.reshape(1, -1, 1, 1)
    shift = shift.reshape(1, -1, 1, 1)

    return scale * (z - mean) / torch.sqrt(var + epsilon) + shift


def residual_block(x, params, epsilon):
    out = F.conv2d(
        x,
        params["conv1_weight"],
        padding=1
    )

    out = custom_bn(
        out,
        params["scale1"],
        params["shift1"],
        epsilon
    )
    out = F.relu(out)

    out = F.conv2d(
        out,
        params["conv2_weight"],
        padding=1
    )

    out = custom_bn(
        out,
        params["scale2"],
        params["shift2"],
        epsilon
    )

    # Residual connection
    return F.relu(x + out)


def policy_head(h, params, epsilon):
    out = F.conv2d(
        h,
        params["policy_conv_weight"]
    )

    out = custom_bn(
        out,
        params["policy_scale"],
        params["policy_shift"],
        epsilon
    )

    out = F.relu(out)
    out = out.flatten(1)

    logits = F.linear(
        out,
        params["policy_linear_weight"],
        params["policy_linear_bias"]
    )

    return logits


def value_head(h, params, epsilon):
    out = F.conv2d(
        h,
        params["value_conv_weight"]
    )

    out = custom_bn(
        out,
        params["value_scale"],
        params["value_shift"],
        epsilon
    )

    out = F.relu(out)
    out = out.flatten(1)

    out = F.linear(
        out,
        params["value_hidden_weight"],
        params["value_hidden_bias"]
    )

    out = F.relu(out)

    out = F.linear(
        out,
        params["value_output_weight"],
        params["value_output_bias"]
    )

    return torch.tanh(out).squeeze(-1)


def compact_policy_value_network(
    x,
    trunk_weight,
    trunk_scale,
    trunk_shift,
    residual_parameters,
    head_parameters,
    epsilon
):
    x = x.to(dtype=torch.float32)

    out = F.conv2d(
        x,
        trunk_weight.to(dtype=torch.float32),
        padding=1
    )

    out = custom_bn(
        out,
        trunk_scale.to(dtype=torch.float32),
        trunk_shift.to(dtype=torch.float32),
        epsilon
    )

    out = F.relu(out)

    for params in residual_parameters:
        params = {
            key: value.to(dtype=torch.float32)
            for key, value in params.items()
        }

        out = residual_block(out, params, epsilon)

    head_parameters = {
        key: value.to(dtype=torch.float32)
        for key, value in head_parameters.items()
    }

    policy_logits = policy_head(
        out,
        head_parameters,
        epsilon
    )

    value = value_head(
        out,
        head_parameters,
        epsilon
    )

    return policy_logits, value
