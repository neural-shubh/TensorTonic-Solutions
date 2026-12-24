# Apply an AlphaGo Residual Block

A residual block allows the network to refine features it already has. A shortcut carries the input to the end of the block while a second path learns a correction. This gives gradients a direct path through the addition wherever the final activation is active.

## Why the two paths fit together

Each $3\times3$ convolution can combine evidence from neighbouring intersections. Two such layers can use information from up to two steps away in either spatial direction. One cell of padding on each side keeps the output aligned with the original grid at stride one. The final correction also needs the same channels as the shortcut.

## Each channel has its own reference scale

For a single channel, the batch and all board positions form one population. If its mean is $\mu$ and variance is $\sigma^2$, an activation $u$ becomes

$$
\gamma\frac{u-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta.
$$

The learned scale $\gamma$ and shift $\beta$ adjust that channel. A positive $\epsilon$ keeps the denominator defined even for a constant channel, whose normalized output then equals $\beta$ throughout.

## The correction can subtract evidence

The first rectified linear activation (ReLU) discards negative values within the branch. The second normalized convolution can still send a negative correction to the shortcut. If the original feature is $3$ and the correction is $-2$, the sum reaches the final activation as $1$. Rectifying the correction early would leave the feature at $3$.

## Common mistakes to avoid

- **Shrinking the grid.** Missing padding breaks correspondence at the addition.
- **Mixing channels.** Strong activations in one feature should not set another feature's mean.
- **Using sample variance.** A correction for a sampled population changes the specified normalization.
- **Assuming an identity output.** A zero correction still leaves the final activation on the shortcut.