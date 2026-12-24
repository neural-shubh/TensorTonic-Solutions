import torch

def encode_go_history(history: list, to_play: int) -> torch.Tensor:
    planes = []
    board = history[0]

    for t in range(8):
        if t < len(history):
            b = history[t]

            planes.append((b == to_play).float())
            planes.append((b == -to_play).float())
        else:
            planes.append(torch.zeros_like(board, dtype=torch.float32))
            planes.append(torch.zeros_like(board, dtype=torch.float32))

    color_plane = torch.ones_like(board, dtype=torch.float32) * (
        1.0 if to_play == 1 else 0.0
    )

    planes.append(color_plane)

    return torch.stack(planes)
