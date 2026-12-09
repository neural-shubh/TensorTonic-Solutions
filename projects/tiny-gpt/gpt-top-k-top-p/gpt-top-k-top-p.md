## Why not just take the most likely token

Holtzman et al. (2020) showed that always taking the most likely token produces bland, repetitive text, while sampling from the whole distribution wanders into the long tail of unlikely tokens. They proposed nucleus sampling, which draws only from the smallest set of tokens holding most of the probability. Unlike a fixed k, that set grows when the model is unsure and shrinks when it is confident.

## Temperature

Dividing logits by a temperature below 1 makes the top tokens even more likely; above 1 spreads probability out. Libraries such as Hugging Face Transformers apply temperature, then top-k, then top-p, the order used here.