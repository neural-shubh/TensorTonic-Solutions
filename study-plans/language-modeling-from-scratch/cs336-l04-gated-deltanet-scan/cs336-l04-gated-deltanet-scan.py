import torch

def gated_deltanet_scan(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> dict:
    original_dtype = q.dtype

    q = q.float()
    k = k.float()
    v = v.float()
    gamma = gamma.float()
    beta = beta.float()

    B, S, Dk = q.shape
    Dv = v.shape[-1]

    state = torch.zeros(B, Dk, Dv, device=q.device, dtype=torch.float32)
    outputs = []

    for t in range(S):
        qt = q[:, t, :]
        kt = k[:, t, :]
        vt = v[:, t, :]

        g = gamma[:, t].view(B, 1, 1)
        b = beta[:, t].view(B, 1, 1)

        key_outer = kt.unsqueeze(2) * kt.unsqueeze(1)

        state = g * (state - b * torch.bmm(key_outer, state))
        state = state + b * kt.unsqueeze(2) * vt.unsqueeze(1)

        yt = torch.bmm(qt.unsqueeze(1), state).squeeze(1)
        outputs.append(yt)

    outputs = torch.stack(outputs, dim=1)

    return {
        "outputs": outputs.to(original_dtype),
        "final_state": state.to(original_dtype)
    }
