
import numpy as np

def neural_guided_mcts(root_state, transitions, legal_actions, players,
                       policy_logits, value_predictions, terminal_values,
                       simulations, cpuct, temperature):

    priors = {}

    for s in legal_actions:
        x = np.array(policy_logits[s], dtype=np.float64)
        e = np.exp(x - np.max(x))
        priors[s] = e / e.sum()

    visits = {
        s: np.zeros(len(legal_actions[s]), dtype=np.int64)
        for s in legal_actions
    }

    totals = {
        s: np.zeros(len(legal_actions[s]), dtype=np.float64)
        for s in legal_actions
    }

    expanded = {root_state}

    for _ in range(simulations):
        s = root_state
        path = []

        while s in expanded and s not in terminal_values:
            actions = legal_actions[s]
            n = visits[s]

            q = np.divide(
                totals[s], n,
                out=np.zeros_like(totals[s]),
                where=n > 0
            )

            score = (
                q + cpuct * priors[s] *
                np.sqrt(n.sum()) / (1 + n)
            )

            i = int(np.argmax(score))
            path.append((s, i))
            s = transitions[s][actions[i]]

        if s in terminal_values:
            value = terminal_values[s]
        else:
            value = value_predictions[s]
            expanded.add(s)

        for parent, i in reversed(path):
            value = -value
            visits[parent][i] += 1
            totals[parent][i] += value

    n = visits[root_state]

    q = np.divide(
        totals[root_state], n,
        out=np.zeros_like(totals[root_state]),
        where=n > 0
    )

    if temperature == 0:
        policy = np.zeros(len(n), dtype=np.float64)
        policy[np.argmax(n)] = 1.0
    else:
        scaled = n.astype(np.float64) / max(n.max(), 1)
        weights = scaled ** (1.0 / temperature)
        policy = weights / weights.sum()

    return n, q, policy
