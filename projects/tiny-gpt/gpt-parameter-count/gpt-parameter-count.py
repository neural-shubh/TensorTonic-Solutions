def count_parameters(vocab_size: int, block_size: int, n_layer: int, n_embd: int, tie_weights: bool) -> dict:

    token_embedding = vocab_size * n_embd
    position_embedding = block_size * n_embd

    attention = 4 * (n_embd * n_embd + n_embd) * n_layer

    mlp = (
        (n_embd * (4 * n_embd) + 4 * n_embd)
        + ((4 * n_embd) * n_embd + n_embd)
    ) * n_layer

    layer_norm = (4 * n_embd * n_layer) + (2 * n_embd)

    lm_head = 0 if tie_weights else vocab_size * n_embd

    total = (
        token_embedding
        + position_embedding
        + attention
        + mlp
        + layer_norm
        + lm_head
    )

    return {
        "token_embedding": token_embedding,
        "position_embedding": position_embedding,
        "attention": attention,
        "mlp": mlp,
        "layer_norm": layer_norm,
        "lm_head": lm_head,
        "total": total
    }