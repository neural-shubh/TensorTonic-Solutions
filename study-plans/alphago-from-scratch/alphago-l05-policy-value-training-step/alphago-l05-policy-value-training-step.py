import torch

def policy_value_training_step(
    features,
    policy_weight,
    policy_bias,
    value_weight,
    value_bias,
    target_policies,
    target_values,
    learning_rate,
    l2_coefficient,
):
    pw = policy_weight.detach().clone().requires_grad_(True)
    pb = policy_bias.detach().clone().requires_grad_(True)
    vw = value_weight.detach().clone().requires_grad_(True)
    vb = value_bias.detach().clone().requires_grad_(True)

    policy_logits = features @ pw.T + pb
    policy_log_probs = torch.log_softmax(policy_logits, dim=-1)

    predicted_values = torch.tanh(features @ vw + vb)

    policy_loss = -(target_policies * policy_log_probs).sum(dim=-1).mean()

    value_loss = torch.mean(
        torch.square(predicted_values - target_values)
    )

    reg_loss = l2_coefficient * sum(
        torch.sum(torch.square(p)) for p in (pw, pb, vw, vb)
    )

    loss = policy_loss + value_loss + reg_loss

    grads = torch.autograd.grad(
        loss,
        (pw, pb, vw, vb)
    )

    with torch.no_grad():
        pw_new = (pw - learning_rate * grads[0]).detach()
        pb_new = (pb - learning_rate * grads[1]).detach()
        vw_new = (vw - learning_rate * grads[2]).detach()
        vb_new = (vb - learning_rate * grads[3]).detach()

        loss_out = loss.detach()

    return loss_out, pw_new, pb_new, vw_new, vb_new