import numpy as np

def legal_go_action_mask(board: list, player: int, seen_positions: list,
                         consecutive_passes: int, move_count: int) -> np.ndarray:

    n = len(board)
    mask = np.zeros(n * n + 1, dtype=bool)

    if consecutive_passes >= 2 or move_count >= 2 * n * n:
        return mask

    b = np.array(board, dtype=int)

    def group(board, r, c):
        color = board[r, c]
        stones = set()
        liberties = set()
        stack = [(r, c)]

        while stack:
            x, y = stack.pop()

            if (x, y) in stones:
                continue

            stones.add((x, y))

            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, d = x + dx, y + dy

                if 0 <= a < n and 0 <= d < n:
                    if board[a, d] == 0:
                        liberties.add((a, d))
                    elif board[a, d] == color and (a, d) not in stones:
                        stack.append((a, d))

        return stones, liberties

    seen = {
        tuple(tuple(row) for row in position)
        for position in seen_positions
    }

    for r in range(n):
        for c in range(n):
            if b[r, c] != 0:
                continue

            temp = b.copy()
            temp[r, c] = player

            # Capture adjacent opponent groups.
            checked = set()

            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                x, y = r + dx, c + dy

                if (0 <= x < n and 0 <= y < n
                        and temp[x, y] == -player
                        and (x, y) not in checked):

                    stones, liberties = group(temp, x, y)
                    checked.update(stones)

                    if not liberties:
                        for a, d in stones:
                            temp[a, d] = 0

            # Reject suicide.
            _, liberties = group(temp, r, c)

            if not liberties:
                continue

            # Reject positional superko.
            position = tuple(tuple(row) for row in temp)

            if position in seen:
                continue

            mask[r * n + c] = True

    # Pass is legal in every nonterminal state.
    mask[n * n] = True

    return mask
