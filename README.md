# TensorTonic Solutions

Welcome to my TensorTonic solutions repository!

Here you'll find my solutions to various machine learning and deep learning problems from [TensorTonic](https://tensortonic.com).

## What is TensorTonic?

TensorTonic is a platform where you can implement core algorithms of Machine Learning from scratch.

This repository contains my personal solutions to these problems, automatically synchronized from the platform.

<!-- tensortonic:start -->
# shubh's TensorTonic Solutions

Verified machine learning implementations completed on [TensorTonic](https://www.tensortonic.com).

<p align="center">
  <img src="https://www.tensortonic.com/api/badge/shubhsh522.svg" alt="TensorTonic Verified Solutions" width="100%" />
</p>

| Problem | Description | Link |
|---|---|---|
| Build the Legal Go Action Mask | Evaluate every intersection action under occupancy, capture, suicide, and positional-superko rules, then append pass at the final action index. | https://www.tensortonic.com/problems/alphago-l01-legal-action-mask |
| Apply a Go Action and Resolve Captures | Apply an already-legal Go action, resolve captures, and update the player, pass count, move count, and terminal status. | https://www.tensortonic.com/problems/alphago-l01-resolve-move |
| Assemble a Compact Dual-Head Network | Compose a compact AlphaGo Zero policy-value network from the established trunk, residual, and head operations. | https://www.tensortonic.com/problems/alphago-l02-compact-policy-value-network |
| Encode AlphaGo Zero Board History | Encode the current board and up to seven earlier boards from the current player's perspective. | https://www.tensortonic.com/problems/alphago-l02-encode-board-history |
| Apply an AlphaGo Residual Block | Apply an AlphaGo Zero residual block in PyTorch with two padded convolutions, channel normalization, ReLU, and a skip connection. | https://www.tensortonic.com/problems/alphago-l02-residual-block |
| Run Deterministic Neural-Guided MCTS | Run deterministic AlphaGo Zero search over a finite two-player game tree using neural priors, values, PUCT, and backup. | https://www.tensortonic.com/problems/alphago-l05-neural-guided-mcts |
| Apply One Policy-Value Head Training Step | Update linear policy and value heads in PyTorch from fixed features, search-policy targets, and bounded outcome targets. | https://www.tensortonic.com/problems/alphago-l05-policy-value-training-step |
| Backpropagate Through a Scalar Neuron | Evaluate one tanh neuron and manually propagate an upstream gradient to its inputs, weights, and bias. | https://www.tensortonic.com/problems/autograd-l04-neuron-backward |
| Gradient-Check an Autodiff Graph | Compare reverse-mode leaf gradients with independent forward finite differences across a scalar computation graph. | https://www.tensortonic.com/problems/autograd-l05-autodiff-gradient-check |
| Run Reverse-Mode Autodiff | Run reverse-mode autodiff over a scalar tree containing leaves and add, multiply, or tanh operations. | https://www.tensortonic.com/problems/autograd-l05-reverse-mode-autodiff |
| Accumulate Shared-Path Gradients | Accumulate Shared-Path Gradients, and return one accumulated gradient for every reachable leaf ID. | https://www.tensortonic.com/problems/autograd-l06-shared-path-gradient-accumulation |
| Evaluate a Multi-Layer Perceptron | Evaluate a supplied multi-layer perceptron by feeding each layer output into the next layer. | https://www.tensortonic.com/problems/autograd-l07-mlp-forward |
| Apply One Full SGD Training Step | Run one complete training step for a tanh neuron over a batch by deriving every gradient manually with tensor arithmetic. | https://www.tensortonic.com/problems/autograd-l08-sgd-training-step |
| Train a Tiny Micrograd MLP | Train a supplied scalar-output MLP with manual reverse-mode differentiation and deterministic gradient descent. | https://www.tensortonic.com/problems/autograd-l08-train-tiny-micrograd-mlp |
| Average Pooling 2D | Apply non-overlapping 2D average pooling to rectangular feature maps while discarding incomplete edge windows. | https://www.tensortonic.com/problems/average-pooling-2d |
| Baseline Predictor | Predict collaborative-filtering ratings from the global mean plus user and item rating biases. | https://www.tensortonic.com/problems/baseline-predictor |
| Batch Normalization (Forward) | Implement the batch-normalization forward pass in NumPy using feature-wise statistics, scale, shift, and numerical stability. | https://www.tensortonic.com/problems/batch-normalization |
| Bigram Probabilities (Add-1 Smoothing) | Estimate bigram probabilities from token sequences using add-one smoothing over a fixed vocabulary. | https://www.tensortonic.com/problems/bigram-probabilities |
| Implement BM25 Ranking Score | Implement BM25 document ranking with term frequency saturation, inverse document frequency, and length normalization. | https://www.tensortonic.com/problems/bm25 |
| 2D Convolution (Image Filtering) | Apply a 2D convolution kernel to a single-channel image with configurable zero-padding and stride. | https://www.tensortonic.com/problems/conv2d-image-filtering |
| Causal Grouped-Query Attention | Compute causal scaled dot-product attention in which each contiguous group of query heads shares one key/value head. | https://www.tensortonic.com/problems/cs336-l03-causal-grouped-query-attention |
| Gated DeltaNet State Update | Decay the recurrent state, erase its component along a unit key, write the new value, and read the just-updated state. | https://www.tensortonic.com/problems/cs336-l04-gated-deltanet-scan |
| Top-k MoE Router with Load Statistics | Route each token to its highest-scoring experts, combine selected outputs, add the shared expert, and report load statistics. | https://www.tensortonic.com/problems/cs336-l04-topk-moe-router |
| Blockwise Online Softmax | Implement stable blockwise online softmax in CUDA for contiguous or strided rows across float32, float16, and bfloat16 inputs. | https://www.tensortonic.com/problems/cs336-l05-blockwise-online-softmax |
| Fused Tiled Matmul and ReLU | Fuse tiled matrix multiplication and ReLU in Triton for strided float16 or bfloat16 CUDA inputs and preallocated outputs. | https://www.tensortonic.com/problems/cs336-l06-triton-matmul-relu |
| Choose a Topology-Aware Parallel Plan | Choose the best feasible data, tensor, pipeline, and context parallel degrees under GPU, memory, batch, sequence, and node constraints. | https://www.tensortonic.com/problems/cs336-l08-topology-aware-parallel-plan |
| Extrapolate Data-Mixture Scaling Curves | Fit one positive-decay curve per named data mixture and select the mixture with the lowest predicted loss at a target scale. | https://www.tensortonic.com/problems/cs336-l09-data-mixture-extrapolation |
| Fit a Data Power Law with a Noise Floor | Fit a positive-decay data scaling law over supplied irreducible-loss candidates and predict loss at target data sizes. | https://www.tensortonic.com/problems/cs336-l09-fit-data-power-law |
| Recover an IsoFLOP Compute-Optimal Frontier | Recover one constrained optimum from each fixed-compute loss sweep and fit the resulting compute-optimal parameter frontier. | https://www.tensortonic.com/problems/cs336-l09-isoflop-optimal-frontier |
| Decode Attention with a KV Cache | Append one key and value position to a KV cache and compute grouped-query attention for the next token. | https://www.tensortonic.com/problems/cs336-l10-kv-cache-decode-step |
| Perform Exact Speculative Sampling | Accept draft tokens using the exact target-to-draft probability ratio and sample the first rejection from the normalized positive residual distribution. | https://www.tensortonic.com/problems/cs336-l10-speculative-sampling |
| Fit Learning-Rate and Batch-Size Scaling | Select measured learning-rate and batch-size optima per model scale, fit independent power laws, and extrapolate both to a target scale. | https://www.tensortonic.com/problems/cs336-l11-hyperparameter-scaling-fit |
| Remove Response-Length Bias from Judge Scores | Fit model utilities and a response-length coefficient, then evaluate every comparison with length difference fixed to zero. | https://www.tensortonic.com/problems/cs336-l12-judge-length-debiasing |
| Fit Elo Ratings from Pairwise Votes | Fit deterministic centered Elo ratings from sparse pairwise outcomes and report comparison-graph connectivity. | https://www.tensortonic.com/problems/cs336-l12-pairwise-elo-fit |
| Compute a Clipped GRPO Surrogate | Compute the masked clipped GRPO surrogate and the fraction of active token ratios outside the clip interval. | https://www.tensortonic.com/problems/cs336-l16-clipped-grpo-surrogate |
| Route Cache-Aware Prefill Requests | Route prefill requests by arrival order using cache reuse and queued work to select among independent workers. | https://www.tensortonic.com/problems/cs336-l18-cache-aware-prefill-routing |
| Decision Tree Best Split | Find the best decision-tree split by evaluating candidate feature thresholds and selecting the largest impurity reduction. | https://www.tensortonic.com/problems/decision-tree-split |
| Tiny U-Net Forward Pass | Assemble a time-conditioned U-Net from scratch with residual blocks, downsampling, upsampling and skip connections. | https://www.tensortonic.com/problems/diffusion-l03-tiny-unet-forward |
| DDIM Step | Implement one DDIM update with eta-controlled stochasticity, optional clipping of the predicted clean sample, and step skipping. | https://www.tensortonic.com/problems/diffusion-l05-ddim-step |
| Toy DDPM Sampler | Capstone: run a full DDPM reverse loop with a tiny time-conditioned MLP, predicted-x0 clipping and the posterior mean and variance. | https://www.tensortonic.com/problems/diffusion-l07-toy-ddpm-sampler |
| Implement Dropout (Training Mode) | Implement training-mode dropout in NumPy with random masking and inverted scaling of retained activations. | https://www.tensortonic.com/problems/dropout-training |
| Gaussian Naive Bayes | Fit Gaussian Naive Bayes class statistics and predict labels from priors and feature likelihoods. | https://www.tensortonic.com/problems/gaussian-naive-bayes |
| Implement Global Average Pooling | Apply global average pooling to spatial feature maps by averaging each channel across its height and width. | https://www.tensortonic.com/problems/global-avg-pooling |
| Implement InfoNCE Loss | Compute InfoNCE contrastive loss from query and key embeddings using temperature-scaled similarities. | https://www.tensortonic.com/problems/info-nce-loss |
| K-Means Centroid Update | Update K-means centroids as cluster means while applying the required behavior for empty clusters. | https://www.tensortonic.com/problems/k-means-centroid-update |
| K-Fold Split (Indices Only) | Generate deterministic K-fold train and validation index splits that use every sample exactly once for validation. | https://www.tensortonic.com/problems/kfold-split |
| KNN Distance + Neighbor Lookup | Find the nearest neighbors of a query point by computing and ordering Euclidean distances to training samples. | https://www.tensortonic.com/problems/knn-distance |
| Logistic Regression Training Loop | Train binary logistic regression in NumPy using sigmoid probabilities, gradient descent, and learned weight and bias parameters. | https://www.tensortonic.com/problems/logistic-regression-training |
| Compute Mean Average Precision (mAP) | Compute mean average precision across ranked retrieval results from per-query relevance labels. | https://www.tensortonic.com/problems/mean-average-precision |
| Naive Bayes Log-Likelihood (Bernoulli) | Compute Bernoulli Naive Bayes log-likelihoods from binary features, class priors, and feature probabilities. | https://www.tensortonic.com/problems/naive-bayes-bernoulli |
| PCA Projection | Project centered observations onto supplied principal components to produce lower-dimensional features. | https://www.tensortonic.com/problems/pca-projection |
| Random Forest Majority Vote | Combine multiple decision-tree predictions with majority voting and deterministic handling of tied classes. | https://www.tensortonic.com/problems/random-forest-vote |
| RNN Step Backward (Vanilla RNN) | Backpropagate through one vanilla RNN timestep to compute input, hidden-state, weight, and bias gradients. | https://www.tensortonic.com/problems/rnn-step-backward |
| Compute ROC Curve from Scores | Construct ROC curve thresholds with corresponding true-positive and false-positive rates from binary scores. | https://www.tensortonic.com/problems/roc-curve |
| ROI Pooling | Pool variable-size regions of interest into fixed spatial output grids using per-bin maximum values. | https://www.tensortonic.com/problems/roi-pooling |
| Implement a Simple CNN Layer (NumPy) | Implement a NumPy CNN layer forward pass with batched valid convolution across channels and bias addition. | https://www.tensortonic.com/problems/simple-cnn-layer |
| Implement Softmax Function | Implement numerically stable softmax by shifting logits before exponentiation and normalizing probabilities. | https://www.tensortonic.com/problems/softmax-function |
| Stratified Train/Test Split | Split indices into train and test sets while approximately preserving the class distribution of each label. | https://www.tensortonic.com/problems/stratified-split |
| Implement TF-IDF Vectorizer | Build TF-IDF document vectors from token counts and inverse document frequency across a text corpus. | https://www.tensortonic.com/problems/tfidf-vectorizer |
| Tiled Matrix Multiplication | Implement shared-memory tiled matrix multiplication in CUDA with synchronized tile loads and partial-tile handling. | https://www.tensortonic.com/problems/tiled-matmul |
| FlashAttention Forward | Implement fused FlashAttention forward in Triton with streamed key-value blocks and online softmax statistics. | https://www.tensortonic.com/problems/triton-flash-attention-fwd |
| Grouped Program-ID Matmul | Implement grouped program-ID matrix multiplication in Triton to improve L2 reuse while preserving tail-safe tiled computation. | https://www.tensortonic.com/problems/triton-grouped-matmul |
| LayerNorm Backward | Implement LayerNorm backward in Triton with row-wise statistics and atomic gradients for scale and bias. | https://www.tensortonic.com/problems/triton-layernorm-backward |
| Split-K Matmul | Implement split-K matrix multiplication in Triton with parallel reduction slices, atomic output accumulation, and tail masks. | https://www.tensortonic.com/problems/triton-split-k-matmul |
| Merge the Most Frequent Pair |  | https://www.tensortonic.com/projects/tiny-gpt/gpt-bpe-merge-step |
| Causal Self-Attention with a Mask |  | https://www.tensortonic.com/projects/tiny-gpt/gpt-causal-attention |
| Multi-Head Causal Attention: Split and Merge |  | https://www.tensortonic.com/projects/tiny-gpt/gpt-multi-head-attention |
| Next-Token Cross-Entropy over a Batch |  | https://www.tensortonic.com/projects/tiny-gpt/gpt-next-token-loss |
| Count the Parameters of a GPT |  | https://www.tensortonic.com/projects/tiny-gpt/gpt-parameter-count |
| Temperature, Top-k and Top-p Sampling Filter |  | https://www.tensortonic.com/projects/tiny-gpt/gpt-top-k-top-p |
| Fine-tuning Architecture | Build BERT fine-tuning utilities for freezing encoder layers and producing sequence or token classification logits. | https://www.tensortonic.com/research/bert/bert-fine-tuning |
| Masked Language Modeling | Implement BERT masked language modeling with the 80-10-10 replacement strategy, training labels, and vocabulary logits. | https://www.tensortonic.com/research/bert/bert-masked-lm |
| Next Sentence Prediction | Create BERT next-sentence prediction pairs and compute binary classification logits for IsNext and NotNext examples. | https://www.tensortonic.com/research/bert/bert-nsp |
| BERT Pooler | Implement the BERT pooler by projecting the first token's hidden state through a dense layer and tanh activation. | https://www.tensortonic.com/research/bert/bert-pooler |
| Segment Embeddings | Build BERT input embeddings by summing learned token, position, and sentence-segment embedding vectors. | https://www.tensortonic.com/research/bert/bert-segment-embedding |
| WordPiece Tokenization | Implement BERT WordPiece tokenization with greedy longest-match subwords, continuation prefixes, and unknown-token fallback. | https://www.tensortonic.com/research/bert/bert-wordpiece |
| BatchNorm in ResNet | Implement ResNet batch normalization with channel statistics, learned scale and bias, and training or inference behavior. | https://www.tensortonic.com/research/resnet/resnet-batch-norm |
| Bottleneck Block | Build a ResNet bottleneck block using 1x1 channel reduction, 3x3 convolution, and 1x1 channel expansion. | https://www.tensortonic.com/research/resnet/resnet-bottleneck |
| Convolutional Block | Implement a ResNet convolutional block with a projected shortcut that matches changed spatial and channel dimensions. | https://www.tensortonic.com/research/resnet/resnet-conv-block |
| Full ResNet Assembly | Assemble a ResNet forward pass from the stem, residual stages, global average pooling, and the classification head. | https://www.tensortonic.com/research/resnet/resnet-full-network |
| Identity Block | Implement a ResNet identity block with a three-layer bottleneck branch, batch normalization, ReLU, and an unchanged skip path. | https://www.tensortonic.com/research/resnet/resnet-identity-block |
| Skip Connection Analysis | Analyze ResNet skip connections by combining residual and identity tensors and tracking gradient flow through the addition. | https://www.tensortonic.com/research/resnet/resnet-skip-connection |
| Complete Vanilla RNN | Assemble a vanilla RNN that processes sequences into recurrent hidden states and per-time-step output logits. | https://www.tensortonic.com/research/rnn/rnn-full-network |
| Scaled Dot-Product Attention | Implement scaled dot-product attention in PyTorch using query-key scores, softmax weights, and value aggregation. | https://www.tensortonic.com/research/transformer/transformers-attention |
| Embedding Layer | Create PyTorch token embeddings and scale each lookup by the square root of the Transformer model dimension. | https://www.tensortonic.com/research/transformer/transformers-embedding |
| Encoder Block | Assemble a Transformer encoder block with multi-head attention, residual paths, layer normalization, and a feed-forward network. | https://www.tensortonic.com/research/transformer/transformers-encoder-block |
| Feed-Forward Network | Implement the Transformer's position-wise feed-forward network with two linear projections and a ReLU activation. | https://www.tensortonic.com/research/transformer/transformers-feed-forward |
| Layer Normalization | Implement Transformer layer normalization in PyTorch using per-token mean, variance, scale, and bias. | https://www.tensortonic.com/research/transformer/transformers-layer-normalization |
| Multi-Head Attention | Build multi-head attention in PyTorch with learned projections, per-head scaled attention, concatenation, and output projection. | https://www.tensortonic.com/research/transformer/transformers-multi-head-attention |
| Positional Encoding | Implement sinusoidal Transformer positional encodings in PyTorch with alternating sine and cosine dimensions. | https://www.tensortonic.com/research/transformer/transformers-positional-encoding |
| Tokenization | Build a word-level Transformer tokenizer with fixed special-token IDs, sorted vocabulary entries, encoding, and decoding. | https://www.tensortonic.com/research/transformer/transformers-tokenization |

View my verified ML profile: [TensorTonic profile](https://www.tensortonic.com/profile/shubhsh522)
<!-- tensortonic:end -->
