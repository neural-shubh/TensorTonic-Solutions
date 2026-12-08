## Why the mask

A GPT is trained on every position of a window at once, and position i is asked to predict token i plus 1. Without the mask, position i could attend to position i plus 1 and copy the answer, so training would look perfect while the model learned nothing it can use when generating, where the future does not exist yet.

## Why divide by the square root of d

Vaswani et al. (2017) noted that dot products of long vectors grow with d, which pushes softmax toward putting all weight on one position and makes gradients tiny. Dividing by the square root of d keeps the scores in a range where softmax stays soft.