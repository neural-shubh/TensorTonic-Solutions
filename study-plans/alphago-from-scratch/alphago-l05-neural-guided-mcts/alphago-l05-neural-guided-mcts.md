# Run Deterministic Neural-Guided MCTS

Neural-guided Monte Carlo tree search spends a limited number of simulations comparing moves. A prior guides exploration, a leaf evaluation estimates the result of a line of play, and repeated visits turn these predictions into evidence for the next decision.

## Action labels and positions in a list

Suppose the root offers actions $2$ and $9$. The second logit belongs to action $9$, even though it occupies slot one. The transition for that choice uses the integer action label $9$. Quoted keys in a serialized example represent the same actions after conversion to integers at the function boundary.

Each expanded state has its own edge statistics. Shifting its logits by the largest score preserves the prior odds while keeping exponential weights bounded.

## The first visits teach different things

At an expanded state with total visits $T$, a move with mean $Q$, prior $P$ and visits $N$ receives the PUCT score

$$
Q+cP\frac{\sqrt{T}}{1+N}.
$$

The constant $c$ weights exploration. At the fresh root all scores tie, so action $2$ wins even if the prior favours $9$. Suppose this reaches a new nonterminal state where the opponent's predicted value is $0.7$. Expansion makes its choices available for later simulations. The current simulation ends here, contributing $-0.7$ to the root edge and no visits to the new state's outgoing edges.

A later traversal may continue through that state. A terminal leaf instead provides a known outcome and never needs outgoing edges. Each visited edge records the evaluation from the perspective of the player who selected it.

## The final distribution comes from visits

Each simulation traverses one root edge. With root counts of three and one, unit temperature gives probabilities $0.75$ and $0.25$ in action order. Lower positive temperatures emphasize larger counts. Relative log counts keep the strongest weight at one even for very small temperatures. At zero temperature a tie for most visits goes to the smallest action label.

## Common mistakes to avoid

- **Confusing slots and labels.** Sparse actions can lead to the wrong child.
- **Playing past a new leaf.** The first evaluation would be replaced by evidence from a deeper state.
- **Using a global visit total.** A new child would inherit exploration pressure from unrelated choices.
- **Keeping the leaf's sign everywhere.** The parent could learn to prefer a win for the opponent.
- **Returning the prior.** The final policy would ignore the simulations.