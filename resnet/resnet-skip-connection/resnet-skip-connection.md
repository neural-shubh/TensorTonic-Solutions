# <span style="font-size: 20px;">Skip Connections / Residual Connections</span>

<span style="font-size: 14px;">Skip connections (also called residual connections or shortcut connections) are the defining architectural innovation of ResNet (He et al., 2015). By adding the input of a block directly to its output via $y = F(x) + x$, they create an additive identity path that preserves gradient flow through arbitrarily deep networks, solving the degradation problem that prevented training of very deep plain networks.</span>

---

## <span style="font-size: 16px;">What It Is</span>

<span style="font-size: 14px;">A skip connection is a direct additive pathway that bypasses one or more layers. Instead of learning the full desired mapping $H(x)$ directly, the stacked layers learn only the **residual** $F(x) = H(x) - x$, and the output is reconstructed as $y = F(x) + x$. The input $x$ is added element-wise to the output of the stacked layers, with no additional parameters or computation.</span>

<span style="font-size: 14px;">Given an input $x$ flowing into a block of two or more layers (typically two $3 \times 3$ convolutions with batch normalization and ReLU), the output of those layers is $F(x)$. The network computes $y = F(x) + x$ and passes that forward. The addition is element-wise and requires matching dimensions.</span>

<span style="font-size: 14px;">This transforms the optimization landscape. The network no longer has to learn the entire transformation from scratch, and only needs to learn how to **adjust** the input. If the optimal transformation is close to identity, the residual $F(x)$ is close to zero, and layers need only learn small perturbations.</span>

---

## <span style="font-size: 16px;">Key Equations</span>

<span style="font-size: 14px;">The core equation of a residual block is:</span>

$$
y = F(x) + x
$$

* <span style="font-size: 14px;">The symbol $x$ is the input to the residual block, for example a feature map of shape $C \times H \times W$.</span>
* <span style="font-size: 14px;">The term $F(x)$ is the residual function learned by the stacked layers. For a two-layer block it is $F(x) = W_2 \cdot \sigma(W_1 \cdot x)$, where $\sigma$ is ReLU.</span>
* <span style="font-size: 14px;">The symbol $y$ is the output of the residual block, which is passed to the next block or to a final classifier.</span>

<span style="font-size: 14px;">During backpropagation the incoming gradient $\frac{\partial L}{\partial y}$ is a row vector that multiplies the block's Jacobian from the left. With a skip connection the result is</span>

$$
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} \cdot \left( \frac{\partial F(x)}{\partial x} + I \right)
$$

* <span style="font-size: 14px;">The matrix $I$ is the identity matrix, which arises from $\frac{\partial x}{\partial x}$. This term gives the incoming gradient a direct path through the block.</span>
* <span style="font-size: 14px;">The matrix $\frac{\partial F(x)}{\partial x}$ is the Jacobian of the residual function. Even when its entries are small, the added $I$ passes the incoming gradient through unchanged.</span>

<span style="font-size: 14px;">Without a skip connection, in a plain network, the same step is</span>

$$
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} \cdot \frac{\partial F(x)}{\partial x}
$$

<span style="font-size: 14px;">This version has no additive identity term. The gradient depends entirely on $\frac{\partial F(x)}{\partial x}$, which is a product of Jacobians through the stacked layers. If any Jacobian has small singular values, the gradient shrinks.</span>

<span style="font-size: 14px;">When dimensions of $x$ and $F(x)$ do not match (for example when the channel count changes or the block downsamples), a linear projection $W_s$ is applied to the shortcut:</span>

$$
y = F(x) + W_s x
$$

<span style="font-size: 14px;">$W_s$ is typically a $1 \times 1$ convolution. He et al. showed that identity shortcuts (no $W_s$) outperform projection shortcuts when dimensions already match, confirming the parameter-free identity path is optimal.</span>

---

## <span style="font-size: 16px;">The Vanishing Gradient Problem</span>

<span style="font-size: 14px;">In a plain deep network, the gradient at an early layer is computed as a product of Jacobians through every subsequent layer:</span>

$$
\frac{\partial \mathcal{L}}{\partial \theta_l} = \frac{\partial \mathcal{L}}{\partial h_L} \cdot \prod_{k=l}^{L-1} \frac{\partial h_{k+1}}{\partial h_k} \cdot \frac{\partial h_l}{\partial \theta_l}
$$

<span style="font-size: 14px;">Each factor $\frac{\partial h_{k+1}}{\partial h_k}$ is a layer Jacobian. If the spectral norm of each Jacobian is less than 1, the product shrinks exponentially with depth.</span>

### <span style="font-size: 14px;">Concrete Example: 50-Layer Plain Network</span>

<span style="font-size: 14px;">Suppose each layer's Jacobian has spectral norm $0.9$ (realistic for poorly scaled weights or saturating nonlinearities). The gradient at layer 1 relative to the output is scaled by:</span>

$$
0.9^{49} \approx 0.00573
$$

<span style="font-size: 14px;">Only about $0.57\%$ of the output gradient reaches the first layer. For a 100-layer network:</span>

$$
0.9^{99} \approx 0.0000295
$$

<span style="font-size: 14px;">The gradient is effectively zero. This is the **vanishing gradient problem**, and it gets worse as the network gets deeper because multiplicative factors compound exponentially.</span>

<span style="font-size: 14px;">Conversely, if Jacobian norms exceed 1 (say $1.1$), the product explodes, since $1.1^{49} \approx 106.7$. This is the **exploding gradient problem**. Both failure modes share the same root cause, which is that gradients in plain networks are products of Jacobians, and products are exponentially sensitive to whether factors are above or below unity.</span>

<span style="font-size: 14px;">Careful initialization (Xavier, He) and batch normalization help keep Jacobian norms near 1 but cannot guarantee it across all layers and training iterations. For very deep networks (50+ layers), these are insufficient. Empirically, deeper plain networks have higher training error than shallower ones, which points to an optimization difficulty and rules out overfitting as the cause.</span>

---

## <span style="font-size: 16px;">How Skip Connections Solve It</span>

<span style="font-size: 14px;">Skip connections change gradient computation from a multiplicative chain to an additive one. For a network of $N$ residual blocks, the output is:</span>

$$
x_N = x_0 + \sum_{i=0}^{N-1} F_i(x_i)
$$

<span style="font-size: 14px;">The gradient with respect to any intermediate activation $x_l$ is</span>

$$
\frac{\partial \mathcal{L}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_N} \cdot \left( 1 + \frac{\partial}{\partial x_l} \sum_{i=l}^{N-1} F_i(x_i) \right)
$$

<span style="font-size: 14px;">The crucial feature is the **additive $1$** (the identity). Even if $\frac{\partial}{\partial x_l} \sum F_i$ is small or noisy, the gradient is at least $\frac{\partial \mathcal{L}}{\partial x_N}$. The output gradient propagates directly to any earlier layer without attenuation through this "gradient highway."</span>

<span style="font-size: 14px;">In a 50-layer residual network, the gradient at layer 1 is not $0.9^{49}$ of the output gradient. It is at minimum the output gradient itself (through the identity path), plus whatever additional gradient flows through the residual paths. The gradient magnitude is bounded below by a non-vanishing quantity regardless of depth.</span>

---

## <span style="font-size: 16px;">The Residual Learning Insight</span>

<span style="font-size: 14px;">The paper's central hypothesis is that learning a residual $F(x) = H(x) - x$ is easier than learning the full mapping $H(x)$ directly. This is a claim about optimization. Both formulations can represent the same functions, and the residual form is the easier one to optimize.</span>

<span style="font-size: 14px;">The argument centers on what happens when the optimal mapping is close to identity.</span>

* <span style="font-size: 14px;">In a **plain network**, the layers must learn $H(x) \approx x$, driving weights to reproduce an identity mapping. This is nontrivial, especially for convolutional layers with no natural identity initialization.</span>
* <span style="font-size: 14px;">In a **residual network**, the layers must learn $F(x) \approx 0$, driving weights toward zero. This is much easier because weight decay and initialization both naturally push weights toward small values.</span>

<span style="font-size: 14px;">The authors confirm this empirically. In trained ResNets, the residual functions $F(x)$ have consistently small magnitudes compared to the skip connection $x$. The learned residuals are small perturbations, confirming that layers learn refinements rather than complete transformations.</span>

<span style="font-size: 14px;">This also explains the **degradation problem**, in which deeper plain networks have higher training error than shallower ones. If additional layers could learn identity mappings, a deeper network should be at least as good as a shallower one. The fact that they perform worse proves optimizing identity-like mappings is genuinely difficult. Residual learning solves this by making identity-like mappings correspond to zero residuals.</span>

---

## <span style="font-size: 16px;">Paper Context: He et al., 2015</span>

<span style="font-size: 14px;">"Deep Residual Learning for Image Recognition" (He, Zhang, Ren, Sun, 2015) from Microsoft Research won first place in ILSVRC 2015 classification, detection, and localization, plus COCO 2015 detection and segmentation.</span>

### <span style="font-size: 14px;">The Degradation Problem</span>

<span style="font-size: 14px;">The paper opens with a counterintuitive observation. A 56-layer plain network has higher training and test error than a 20-layer one. Overfitting cannot explain this, because the training error is also higher, and the authors call this optimization failure the degradation problem.</span>

### <span style="font-size: 14px;">152 Layers Trained Successfully</span>

<span style="font-size: 14px;">ResNet-152 achieved 3.57% top-5 error on ImageNet, surpassing human-level performance (~5.1%). The paper also demonstrated training up to 1,202 layers on CIFAR-10. The critical achievement was that training error continued to decrease with depth, proving skip connections resolved the degradation problem.</span>

### <span style="font-size: 14px;">Design Choices</span>

<span style="font-size: 14px;">"The shortcut connections introduce neither extra parameter nor computation complexity." Identity shortcuts are preferred over projection shortcuts. Each residual block contains two $3 \times 3$ convolutions (ResNet-34) or a bottleneck with $1 \times 1$, $3 \times 3$, $1 \times 1$ convolutions (ResNet-50/101/152). Batch normalization follows each convolution, and ReLU is applied after the addition.</span>

---

## <span style="font-size: 16px;">Numerical Example: 3 Layers With and Without Skips</span>

<span style="font-size: 14px;">Consider a 3-layer network with scalar input $x_0 = 2.0$, scalar weights $w_k$, and layer function $h_{k+1} = w_k \cdot h_k$. Let $w_1 = 0.5$, $w_2 = 0.6$, $w_3 = 0.7$.</span>

### <span style="font-size: 14px;">Case 1: Plain Network</span>

<span style="font-size: 14px;">The forward pass of the plain network gives</span>

$$
h_1 = 0.5 \times 2.0 = 1.0
$$

$$
h_2 = 0.6 \times 1.0 = 0.6
$$

$$
h_3 = 0.7 \times 0.6 = 0.42
$$

<span style="font-size: 14px;">The gradient at $x_0$ is the product of the three weights.</span>

$$
\frac{\partial h_3}{\partial x_0} = w_3 \cdot w_2 \cdot w_1 = 0.7 \times 0.6 \times 0.5 = 0.21
$$

<span style="font-size: 14px;">Only 21% of the output gradient reaches the input. With 50 layers at an average weight of $0.6$, the factor is $0.6^{50} \approx 8.1 \times 10^{-12}$, which is effectively zero.</span>

### <span style="font-size: 14px;">Case 2: Residual Network</span>

<span style="font-size: 14px;">Each layer computes $h_{k+1} = w_k \cdot h_k + h_k = (w_k + 1) \cdot h_k$.</span>

<span style="font-size: 14px;">The forward pass of the residual network gives</span>

$$
h_1 = 1.5 \times 2.0 = 3.0
$$

$$
h_2 = 1.6 \times 3.0 = 4.8
$$

$$
h_3 = 1.7 \times 4.8 = 8.16
$$

<span style="font-size: 14px;">The gradient at $x_0$ is the product of the three shifted weights.</span>

$$
\frac{\partial h_3}{\partial x_0} = (w_3 + 1)(w_2 + 1)(w_1 + 1) = 1.7 \times 1.6 \times 1.5 = 4.08
$$

<span style="font-size: 14px;">The gradient is $4.08$ with skip connections and $0.21$ without them. Skip connections shift each factor from $w_k < 1$ to $w_k + 1 > 1$, preventing gradient vanishing.</span>

* <span style="font-size: 14px;">The plain network gradient is $\prod w_k = 0.21$, and it shrinks exponentially with depth.</span>
* <span style="font-size: 14px;">The residual network gradient is $\prod (w_k + 1) = 4.08$, and it stays large.</span>

<span style="font-size: 14px;">At 50 layers with every weight equal to $0.6$, the plain network gives $0.6^{50} \approx 8.1 \times 10^{-12}$ and the residual network gives $1.6^{50} \approx 1.6 \times 10^{10}$. In practice, batch normalization and weight decay keep gradients well-behaved, and the added $1$ is what prevents vanishing.</span>

---

## <span style="font-size: 16px;">Jacobian Chains With PyTorch Tensors</span>

<span style="font-size: 14px;">With more than one feature, each scalar weight becomes an $n \times n$ Jacobian matrix $J_l$ and the gradient becomes a row vector $g$ with $n$ entries. In PyTorch the $L$ Jacobians are stacked in one tensor of shape $(L, n, n)$, and looping over that tensor yields one $(n, n)$ matrix per layer in order. The plain update is $g \leftarrow gJ_l$ and the residual update is $g \leftarrow g + gJ_l$, and both are repeated once per layer starting from $g = x$.</span>

<span style="font-size: 14px;">A 1D tensor placed on the left of the matrix multiplication operator acts as a row vector, so entry $j$ of $gJ$ is $\sum_i g_i J_{ij}$. The side matters whenever $J$ is not symmetric. For $g = [1, 2]$ and $J$ with rows $[1, 2]$ and $[3, 4]$, the row-vector product $gJ$ is $[7, 10]$, while the product with $g$ on the right is $[5, 11]$.</span>

<span style="font-size: 14px;">Take $x = [2, 1]$ and two different Jacobians, where $J_1$ has rows $[0.546, 0.182]$ and $[0.091, 0.637]$ and $J_2$ has rows $[0.273, 0.364]$ and $[0.455, 0.182]$. The plain chain gives</span>

$$
xJ_1 = [1.183, 1.001]
$$

$$
(xJ_1)J_2 = [0.778414, 0.612794]
$$

<span style="font-size: 14px;">The residual chain adds the current gradient back at every layer.</span>

$$
g_1 = x + xJ_1 = [3.183, 2.001]
$$

$$
g_1J_2 = [1.779414, 1.522794]
$$

$$
g_2 = g_1 + g_1J_2 = [4.962414, 3.523794]
$$

<span style="font-size: 14px;">The identity term has to be added inside the loop. Adding $x$ only once after the plain chain gives $[2.778414, 1.612794]$, which is a different vector. The order of the layers also matters, because applying $J_2$ before $J_1$ in the plain chain gives $[0.629356, 0.761852]$. With zero layers nothing is applied and both chains return a copy of $x$.</span>

---

## <span style="font-size: 16px;">Modern Impact</span>

<span style="font-size: 14px;">Skip connections have become the most ubiquitous architectural pattern in deep learning, appearing far beyond their original CNN context.</span>

### <span style="font-size: 14px;">Transformers and the Residual Stream</span>

<span style="font-size: 14px;">Every transformer block uses two skip connections, with one around self-attention and one around the feed-forward sub-layer. The "residual stream" interpretation views the sequence of residual additions as a shared communication channel that attention heads and MLPs read from and write to. Without skip connections, transformers cannot be trained at the depths required for modern language models.</span>

### <span style="font-size: 14px;">U-Net</span>

<span style="font-size: 14px;">U-Net (Ronneberger et al., 2015) uses skip connections between corresponding encoder and decoder layers, **concatenating** (not adding) feature maps. These allow the decoder to recover fine spatial details lost during downsampling and are essential for segmentation and modern diffusion models.</span>

### <span style="font-size: 14px;">DenseNet</span>

<span style="font-size: 14px;">DenseNet (Huang et al., 2017) connects every layer to every subsequent layer via concatenation, so that $x_l = H_l([x_0, x_1, \ldots, x_{l-1}])$. This maximizes feature reuse and gradient flow but increases memory compared to ResNet's additive shortcuts.</span>

---

## <span style="font-size: 16px;">Pitfalls</span>

### <span style="font-size: 14px;">Applying Activation After Addition Kills the Gradient Highway</span>

<span style="font-size: 14px;">In the original ResNet ("post-activation"), ReLU is applied **after** the addition, as in $\text{ReLU}(F(x) + x)$. This means the identity path passes through a ReLU, which clips negative values and partially blocks gradient flow. The "pre-activation ResNet" (He et al., 2016) moves BN and ReLU **before** the weight layers, leaving the identity path completely clean, with $y = F(\text{BN}(\text{ReLU}(x))) + x$. For deep ResNets (100+ layers), pre-activation significantly improves performance.</span>

### <span style="font-size: 14px;">Confusing Skip Connections With Dense Connections</span>

<span style="font-size: 14px;">ResNet uses **element-wise addition**, $y = F(x) + x$. DenseNet uses **channel-wise concatenation**, $y = [F(x), x]$. Addition preserves tensor dimensions and adds no parameters. Concatenation increases the channel count, growing memory and computation in subsequent layers. Implementing one when the other is intended produces a fundamentally different architecture.</span>

### <span style="font-size: 14px;">Dimension Mismatch in the Shortcut Path</span>

<span style="font-size: 14px;">Element-wise addition requires $F(x)$ and $x$ to have identical shapes. When a block changes channels or applies strided convolution, the shortcut needs a $1 \times 1$ projection convolution with matching stride. Forgetting this causes shape mismatch errors. Conversely, applying a projection when dimensions already match wastes parameters and performs worse than the identity shortcut, as shown in the paper.</span>

### <span style="font-size: 14px;">Placing Skip Connections Around Single Layers</span>

<span style="font-size: 14px;">A single-layer residual block $y = w \cdot x + x = (w + 1) \cdot x$ is equivalent to a plain linear layer with a shifted weight, providing no representational benefit. The nonlinearity between stacked layers within a block is what gives $F(x)$ the capacity to learn useful transformations. Skip connections around single linear layers are mathematically trivial.</span>

### <span style="font-size: 14px;">Wrong Addition Dimensions</span>

<span style="font-size: 14px;">A common implementation error is adding tensors along the wrong axis or broadcasting incorrectly. The addition in $y = F(x) + x$ must be strictly element-wise across all dimensions ($C \times H \times W$). Broadcasting a $(C \times 1 \times 1)$ tensor across spatial dimensions or summing along the channel axis silently corrupts the gradient flow that skip connections are designed to preserve.</span>

---