import jax
import jax.numpy as jnp

def speculative_accept(draft_tokens: jax.Array, draft_probs: jax.Array, target_probs: jax.Array, accept_uniforms: jax.Array, sample_uniforms: jax.Array) -> dict:
    B, G = draft_tokens.shape

    draft_selected = jnp.take_along_axis(
        draft_probs, draft_tokens[..., None], axis=-1
    )[..., 0]

    target_selected = jnp.take_along_axis(
        target_probs[:, :G], draft_tokens[..., None], axis=-1
    )[..., 0]

    passed = accept_uniforms < (target_selected / draft_selected)
    num_accepted = jnp.sum(jnp.cumprod(passed, axis=-1), axis=-1)

    pos = jnp.minimum(num_accepted, G - 1)

    p = target_probs[jnp.arange(B), num_accepted]

    q = draft_probs[jnp.arange(B), pos]

    residual = jnp.maximum(p - q, 0)
    probs = jnp.where((num_accepted < G)[:, None], residual, p)

    probs = probs / jnp.sum(probs, axis=-1, keepdims=True)

    cumulative = jnp.cumsum(probs, axis=-1)
    sampled = jnp.sum(sample_uniforms[:, None] >= cumulative, axis=-1)
    sampled = sampled.astype(jnp.int32)

    positions = jnp.arange(G + 1)[None, :]

    tokens = jnp.where(
        positions < num_accepted[:, None],
        jnp.pad(draft_tokens, ((0, 0), (0, 1)), constant_values=-1),
        jnp.where(
            positions == num_accepted[:, None],
            sampled[:, None],
            -1
        )
    )

    return {
        "num_accepted": num_accepted.astype(jnp.int32),
        "tokens": tokens.astype(jnp.int32)
    }
