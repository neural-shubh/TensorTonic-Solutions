import jax
import jax.numpy as jnp

def accumulate_gradients(params, x, y, num_microbatches):
    batch_size = x.shape[0]
    microbatch_size = batch_size // num_microbatches

    xs = x.reshape(num_microbatches, microbatch_size, x.shape[1])
    ys = y.reshape(num_microbatches, microbatch_size, y.shape[1])

    def loss_fn(p, xb, yb):
        h = jnp.tanh(xb @ p["w1"] + p["b1"])
        o = h @ p["w2"] + p["b2"]
        return jnp.mean(jnp.sum((o - yb) ** 2, axis=1))

    value_and_grad_fn = jax.value_and_grad(loss_fn)

    zero_grads = jax.tree.map(jnp.zeros_like, params)

    def step(carry, batch):
        total_loss, total_grads = carry
        xb, yb = batch

        loss, grads = value_and_grad_fn(params, xb, yb)

        total_loss = total_loss + loss / num_microbatches
        total_grads = jax.tree.map(
            lambda a, b: a + b / num_microbatches,
            total_grads,
            grads
        )

        return (total_loss, total_grads), None

    (loss, grads), _ = jax.lax.scan(
        step,
        (jnp.array(0.0, dtype=jnp.float32), zero_grads),
        (xs, ys)
    )

    return {
        "loss": loss,
        "grads": grads
    }
