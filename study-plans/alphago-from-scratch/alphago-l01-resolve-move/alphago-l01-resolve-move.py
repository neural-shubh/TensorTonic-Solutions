import numpy as np

def resolve_go_action(board: list, player: int, action: int, consecutive_passes: int, move_count: int) -> tuple:
    """
    Returns: a tuple: next board, player, captures, consecutive passes, move count, terminal.
    """
    board = np.array(board, dtype=int).copy()
    n = board.shape[0]

    next_player = -player
    captures = 0
    move_count += 1

    if action == n * n:
        consecutive_passes += 1

    else:
        consecutive_passes = 0

        row, col = divmod(action, n)
        board[row, col] = player

        visited = set()
        captured = set()

        directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]

        for dr, dc in directions:
            r, c = row + dr, col + dc

            if not (0 <= r < n and 0 <= c < n):
                continue

            if board[r, c] != -player or (r, c) in visited:
                continue

            group = set()
            stack = [(r, c)]
            has_liberty = False

            while stack:
                cr, cc = stack.pop()

                if (cr, cc) in group:
                    continue

                group.add((cr, cc))

                for drow, dcol in directions:
                    nr, nc = cr + drow, cc + dcol

                    if not (0 <= nr < n and 0 <= nc < n):
                        continue

                    if board[nr, nc] == 0:
                        has_liberty = True

                    elif board[nr, nc] == -player and (nr, nc) not in group:
                        stack.append((nr, nc))

            visited.update(group)

            if not has_liberty:
                captured.update(group)

        for r, c in captured:
            board[r, c] = 0

        captures = len(captured)

    terminal = consecutive_passes >= 2 or move_count >= 2 * n * n

    return board, next_player, captures, consecutive_passes, move_count, terminal
