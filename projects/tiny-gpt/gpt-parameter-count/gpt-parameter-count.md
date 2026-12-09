## Where the size goes

In GPT-2 small, about 31 percent of the parameters are the token table, about two thirds sit in the 12 blocks, and the MLPs alone hold almost half, because each block's MLP has twice the parameters of its attention. In a tiny character model the table is small and nearly everything is in the blocks.

## Weight tying

Press and Wolf (2017) showed that a language model can use the same matrix to read tokens in and to score tokens out, which saves V times d parameters and improved perplexity in their experiments. GPT-2 does this, which is why it has 124 million parameters and not 163 million.