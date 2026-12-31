import jax
import jax.numpy as jnp
from jax import lax

def beam_search_step(beam_scores: jax.Array, log_probs: jax.Array, histories: jax.Array, cache: dict) -> dict:
    totals = beam_scores[:, :, None] + log_probs

    B, K, V = log_probs.shape

    scores, indices = lax.top_k(totals.reshape(B, K * V), K)

    parents = (indices // V).astype(jnp.int32)
    tokens = (indices % V).astype(jnp.int32)

    histories = jax.vmap(lambda h, p: h[p])(histories, parents)
    histories = jnp.concatenate([histories, tokens[:, :, None]], axis=2)

    cache = jax.tree.map(
        lambda x: jax.vmap(lambda row, p: row[p])(x, parents),
        cache
    )

    return {
        "scores": scores.astype(jnp.float32),
        "tokens": tokens,
        "parents": parents,
        "histories": histories.astype(jnp.int32),
        "cache": cache
    }
