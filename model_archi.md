# Model Architecture — Mathematical Foundations

> Detailed mathematical derivation of all 6 models in the Heat Kernel Diffusion TSP framework.

---

## 1. Preliminaries

### 1.1 Problem Setting

Given $N$ cities with coordinates $\mathbf{X} \in \mathbb{R}^{N \times 2}$, the TSP asks for a permutation $\pi$ that minimizes:

$$\mathcal{L}_{\text{tour}} = \sum_{i=1}^{N} \| \mathbf{x}_{\pi(i)} - \mathbf{x}_{\pi(i+1 \bmod N)} \|_2$$

We construct a **complete weighted graph** $G = (V, E, W)$ where:
- Vertices $V = \{1, \ldots, N\}$ correspond to cities
- Edge weight $w_{ij} = \exp\left(-\frac{\|\mathbf{x}_i - \mathbf{x}_j\|^2}{2\sigma^2}\right)$ is a Gaussian kernel ($\sigma = 0.15$)
- Self-loops are removed: $w_{ii} = 0$

### 1.2 Graph Laplacian

The **symmetric normalized Laplacian** is:

$$\mathbf{L} = \mathbf{I} - \mathbf{D}^{-1/2} \mathbf{W} \mathbf{D}^{-1/2}$$

where $\mathbf{D} = \text{diag}(d_1, \ldots, d_N)$ with $d_i = \sum_j w_{ij}$.

**Properties:**
- $\mathbf{L}$ is positive semi-definite with eigenvalues $0 = \lambda_1 \leq \lambda_2 \leq \cdots \leq \lambda_N \leq 2$
- Admits spectral decomposition: $\mathbf{L} = \mathbf{U} \boldsymbol{\Lambda} \mathbf{U}^\top$
- Encodes the **intrinsic geometry** of the point cloud

### 1.3 Heat Equation on Graphs

The continuous heat equation on a Riemannian manifold $\mathcal{M}$:

$$\frac{\partial u(\mathbf{x}, t)}{\partial t} = -\Delta u(\mathbf{x}, t)$$

has solution $u(\mathbf{x}, t) = e^{-t\Delta} u(\mathbf{x}, 0)$.

On a **graph**, the discrete analogue replaces $\Delta$ with $\mathbf{L}$:

$$\mathbf{h}(t) = e^{-t\mathbf{L}} \mathbf{h}(0)$$

where $e^{-t\mathbf{L}}$ is the **heat kernel matrix**. Using the spectral decomposition:

$$e^{-t\mathbf{L}} = \mathbf{U} \, \text{diag}(e^{-t\lambda_1}, \ldots, e^{-t\lambda_N}) \, \mathbf{U}^\top$$

**Physical interpretation:** At time $t$, heat placed at node $i$ diffuses to node $j$ with intensity $(e^{-t\mathbf{L}})_{ij}$. Small $t$ captures local structure; large $t$ captures global structure.

### 1.4 Chebyshev Approximation

Direct computation of $e^{-t\mathbf{L}}$ requires $O(N^3)$ eigendecomposition. We use a **Chebyshev polynomial approximation** of order $K$:

$$e^{-t\mathbf{L}} \approx \sum_{k=0}^{K-1} c_k(t) \, T_k(\tilde{\mathbf{L}})$$

where:
- $\tilde{\mathbf{L}} = \mathbf{L} - \mathbf{I}$ (shifted to $[-1, 1]$)
- $T_k$ are Chebyshev polynomials: $T_0(x) = 1$, $T_1(x) = x$, $T_{k+1}(x) = 2x T_k(x) - T_{k-1}(x)$
- $c_k(t) = 2 \, I_k(-t) \, e^{-t}$ for $k \geq 1$, $c_0(t) = I_0(-t) \, e^{-t}$
- $I_k$ is the modified Bessel function of the first kind

**Complexity:** $O(K \cdot |\mathcal{E}|)$ per application (or $O(K \cdot N^2)$ for complete graphs).

The key advantage is the **three-term recurrence**:

$$T_k(\tilde{\mathbf{L}}) \mathbf{h} = 2 \tilde{\mathbf{L}} \left[ T_{k-1}(\tilde{\mathbf{L}}) \mathbf{h} \right] - T_{k-2}(\tilde{\mathbf{L}}) \mathbf{h}$$

This allows computing $\{T_0 \mathbf{h}, T_1 \mathbf{h}, \ldots, T_{K-1} \mathbf{h}\}$ once, then reusing for all diffusion times $t$.

---

## 2. Baseline Models

### 2.1 Standard GNN (GCN)

A vanilla 5-layer Graph Convolutional Network (Kipf & Welling, 2017).

**Architecture:**

$$\mathbf{h}^{(0)} = \text{Linear}_{2 \to D}(\mathbf{X})$$

$$\mathbf{h}^{(\ell+1)} = \text{ReLU}\left( \text{BN}\left( \hat{\mathbf{A}} \mathbf{h}^{(\ell)} \mathbf{W}^{(\ell)} \right) \right) + \mathbf{h}^{(\ell)}$$

$$\mathbf{Z} = \text{Linear}_{D \to D}(\mathbf{h}^{(L)})$$

where:
- $\hat{\mathbf{A}} = \mathbf{D}^{-1/2} \mathbf{W} \mathbf{D}^{-1/2}$ is the symmetric normalized adjacency
- $\mathbf{W}^{(\ell)} \in \mathbb{R}^{D \times D}$ are learnable weights
- BN = BatchNorm, residual connections are used
- $L = 5$ layers, $D = 128$

**Message passing rule:**

$$m_i^{(\ell)} = \sum_{j} \hat{A}_{ij} \, \mathbf{h}_j^{(\ell)}$$

Each node aggregates a **degree-weighted average** of its neighbors. The problem: after $L$ layers, all nodes converge to the same representation (**over-smoothing**).

**Parameters:** 100,736

---

### 2.2 Graph Attention Network (GATv2)

Multi-head GATv2 (Brody et al., 2022) with dynamic attention.

**Attention mechanism (per head $h$):**

$$\mathbf{q}_i^{(h)} = \mathbf{W}^{(h)} \mathbf{h}_i, \quad \mathbf{k}_j^{(h)} = \mathbf{W}^{(h)} \mathbf{h}_j$$

$$e_{ij}^{(h)} = \mathbf{a}^{(h)\top} \text{LeakyReLU}\left( \mathbf{q}_i^{(h)} + \mathbf{k}_j^{(h)} \right)$$

$$\alpha_{ij}^{(h)} = \text{softmax}_j(e_{ij}^{(h)}) = \frac{\exp(e_{ij}^{(h)})}{\sum_{k \neq i} \exp(e_{ik}^{(h)})}$$

**Aggregation:**

$$\mathbf{h}_i' = \text{ELU}\left( \text{BN}\left( \bigg\|_{h=1}^{H} \sum_{j \neq i} \alpha_{ij}^{(h)} \mathbf{k}_j^{(h)} \right) \right) + \mathbf{h}_i$$

where $\|$ denotes concatenation across $H = 4$ heads, each with dimension $D/H = 32$.

**Key difference from GATv1:** In GATv2, the attention is computed *after* applying LeakyReLU to the sum $\mathbf{q}_i + \mathbf{k}_j$, making attention a function of both nodes (dynamic). GATv1 computes attention as $\mathbf{a}^\top [\mathbf{q}_i \| \mathbf{k}_j]$ before the nonlinearity (static ranking).

**For TSP:** On complete graphs, GAT computes full $N \times N$ attention, enabling global receptive field at the cost of $O(N^2 H D)$ computation.

**Parameters:** 100,736

---

## 3. Heat Kernel Model Variants

### 3.1 HeatKernelFeatureGNN — Multi-Scale Feature Extraction

**Core idea:** Use multi-scale heat diffusion as a **geometric feature extractor**, then feed enriched features into a standard GNN.

**Mathematical pipeline:**

**Step 1: Initial projection**
$$\mathbf{h}_0 = \text{Linear}_{2 \to D}(\mathbf{X}) \in \mathbb{R}^{N \times D}$$

**Step 2: Multi-scale diffusion** at $S = 4$ learnable timescales $\{t_1, t_2, t_3, t_4\}$

The times are parameterized as $t_s = e^{\theta_s}$ where $\theta_s$ are learnable (initialized at $\log(0.5), \log(2), \log(5), \log(10)$):

$$\mathbf{h}_{t_s} = e^{-t_s \mathbf{L}} \mathbf{h}_0 \quad \text{for } s = 1, \ldots, S$$

Each $\mathbf{h}_{t_s} \in \mathbb{R}^{N \times D}$ represents the input features "seen" at a different geometric scale:

| Time $t_s$ | Scale | What it captures |
|---|---|---|
| $t_1 = 0.5$ | Local | Immediate neighborhood (2–3 nearest cities) |
| $t_2 = 2.0$ | Medium | Extended neighborhood (5–10 cities) |
| $t_3 = 5.0$ | Large | Regional structure (clusters) |
| $t_4 = 10.0$ | Global | Entire tour topology |

**Step 3: Feature fusion**

$$\mathbf{h}_{\text{cat}} = [\mathbf{h}_0 \| \mathbf{h}_{t_1} \| \cdots \| \mathbf{h}_{t_S}] \in \mathbb{R}^{N \times (S+1)D}$$

$$\mathbf{h}_{\text{fused}} = \text{ReLU}\left( \text{LayerNorm}\left( \text{Linear}_{(S+1)D \to D}(\mathbf{h}_{\text{cat}}) \right) \right)$$

**Step 4: GNN backbone** (same as Baseline GNN)

$$\mathbf{h}^{(\ell+1)} = \text{ReLU}\left( \text{BN}\left( \hat{\mathbf{A}} \mathbf{h}^{(\ell)} \mathbf{W}^{(\ell)} \right) \right) + \mathbf{h}^{(\ell)}$$

**Step 5: Output projection**
$$\mathbf{Z} = \text{Linear}_{D \to D}(\mathbf{h}^{(L)})$$

**Why it works:** Standard GNN with coordinates $\mathbf{X} \in \mathbb{R}^{N \times 2}$ starts with only positional information. The heat kernel enriches each node with **geometric context at multiple scales** before message passing even begins. Node $i$ now "knows" about its local cluster ($t=0.5$) and its global position relative to distant cities ($t=10$).

**Efficient implementation:** The Chebyshev recurrence $\{T_0 \mathbf{h}_0, \ldots, T_{K-1} \mathbf{h}_0\}$ is computed once, then all $S$ diffusion scales are obtained by varying the Bessel coefficients. This is $O(K \cdot N^2)$ regardless of $S$.

**Parameters:** 183,044

---

### 3.2 HeatKernelDistanceGNN — Diffusion-Distance Weighted Messages

**Core idea:** Replace the fixed adjacency weights $\hat{A}_{ij}$ with **heat kernel diffusion distances** that capture intrinsic graph geometry.

**Heat Kernel Distance (Coifman & Lafon, 2006):**

$$d_{\text{HK}}(i, j) = \frac{1}{S} \sum_{s=1}^{S} \| \mathbf{K}_{t_s}[i, :] - \mathbf{K}_{t_s}[j, :] \|_2$$

where $\mathbf{K}_{t_s} = e^{-t_s \mathbf{L}}$ is the heat kernel matrix. Crucially, we compute $\mathbf{K}_{t_s}$ by applying the heat kernel to the **identity matrix**:

$$\mathbf{K}_{t_s} = e^{-t_s \mathbf{L}} \mathbf{I}_N$$

So row $i$ of $\mathbf{K}_{t_s}$ is the heat distribution starting from a delta at node $i$ after time $t_s$.

**Intuition:** $d_{\text{HK}}(i, j)$ is small when nodes $i$ and $j$ have similar "heat signatures" — meaning they occupy similar positions in the graph's intrinsic geometry, even if their Euclidean distance is large.

**Message passing with HK distance:**

$$\alpha_{ij} = \frac{\exp\left( -d_{\text{HK}}(i, j) / \tau \right)}{\sum_{k \neq i} \exp\left( -d_{\text{HK}}(i, k) / \tau \right)}$$

where $\tau$ is a **learnable temperature** (initialized at 1.0, clamped to $\tau \geq 10^{-3}$).

$$\mathbf{m}_j = \text{Linear}(\mathbf{h}_j)$$

$$\mathbf{a}_i = \frac{\sum_{j \neq i} \alpha_{ij} \, \mathbf{m}_j}{\sum_{j \neq i} \alpha_{ij}}$$

**GRU update (instead of simple linear):**

$$\mathbf{h}_i' = \text{GRU}(\mathbf{a}_i, \mathbf{h}_i)$$

The GRU allows the model to **selectively incorporate** aggregated messages while retaining node identity:

$$\mathbf{z}_i = \sigma(\mathbf{W}_z \mathbf{a}_i + \mathbf{U}_z \mathbf{h}_i)$$
$$\mathbf{r}_i = \sigma(\mathbf{W}_r \mathbf{a}_i + \mathbf{U}_r \mathbf{h}_i)$$
$$\tilde{\mathbf{h}}_i = \tanh(\mathbf{W}_h \mathbf{a}_i + \mathbf{U}_h (\mathbf{r}_i \odot \mathbf{h}_i))$$
$$\mathbf{h}_i' = (1 - \mathbf{z}_i) \odot \mathbf{h}_i + \mathbf{z}_i \odot \tilde{\mathbf{h}}_i$$

**Why it fights over-smoothing:** The weights $\alpha_{ij}$ are **not uniform** — geometrically dissimilar nodes contribute very little. The GRU gate $\mathbf{z}_i$ can further suppress messages when the aggregation is uninformative. This selective attention prevents the feature collapse seen in standard GNNs.

**Parameters:** 596,105

---

### 3.3 HeatKernelFull — Combined Features + Distance (Proposed Model)

**Core idea:** Combine the benefits of both approaches — use heat kernel features for input enrichment AND heat kernel distances for message weighting.

**Mathematical pipeline:**

$$\mathbf{h}_0 = \text{Linear}_{2 \to D}(\mathbf{X})$$

$$\mathbf{h}_{t_s} = e^{-t_s \mathbf{L}} \mathbf{h}_0 \quad \text{(multi-scale features)}$$

$$\mathbf{h}_{\text{fused}} = \text{ReLU}\left( \text{LN}\left( \text{Linear}\left( [\mathbf{h}_0 \| \mathbf{h}_{t_1} \| \cdots \| \mathbf{h}_{t_S}] \right) \right) \right)$$

$$d_{\text{HK}}(i, j) = \frac{1}{S} \sum_{s=1}^{S} \| (e^{-t_s \mathbf{L}})_{i,:} - (e^{-t_s \mathbf{L}})_{j,:} \|_2 \quad \text{(HK distance)}$$

$$\alpha_{ij} = \exp(-d_{\text{HK}}(i,j) / \tau), \quad \mathbf{h}_i^{(\ell+1)} = \text{GRU}\left( \frac{\sum_j \alpha_{ij} \, \mathbf{W} \mathbf{h}_j^{(\ell)}}{\sum_j \alpha_{ij}}, \, \mathbf{h}_i^{(\ell)} \right) + \mathbf{h}_i^{(\ell)}$$

$$\mathbf{Z} = \text{Linear}_{D \to D}(\mathbf{h}^{(L)})$$

**Why the combination matters:**

The features and distances provide **complementary information**:

| Component | What it provides | Limitation alone |
|---|---|---|
| HK Features | Rich multi-scale geometric context per node | Still uses uniform adjacency for aggregation |
| HK Distance | Geometry-aware message weighting | Starts from raw 2D coordinates only |
| **HK Full** | **Both** — rich features + selective aggregation | Higher compute cost |

The HK Features give each node a "panoramic view" of the graph at multiple scales. The HK Distance then ensures that messages are weighted by geometric relevance, not just graph adjacency.

**Parameters:** 678,409

---

### 3.4 HeatKernelHierarchical — Spectral Clustering + Coarse-to-Fine

**Core idea:** Use heat kernel eigenvectors for **spectral clustering** to identify natural city groupings, then solve via hierarchical message passing: coarse (inter-cluster) → fine (intra-cluster).

**Step 1: Heat kernel at local scale**

$$\mathbf{K}_{\text{local}} = e^{-0.5 \cdot \mathbf{L}} \mathbf{I}_N$$

Using $t = 0.5$ captures only local neighborhood structure.

**Step 2: Spectral clustering**

Compute eigendecomposition of $\mathbf{K}_{\text{local}}$:

$$\mathbf{K}_{\text{local}} = \mathbf{V} \boldsymbol{\Sigma} \mathbf{V}^\top$$

Take the top-$C$ eigenvectors $\mathbf{V}_{:, N-C+1:N} \in \mathbb{R}^{N \times C}$ (corresponding to largest eigenvalues) as spectral embeddings, then run **K-means** ($C = 5$ clusters, 5 iterations):

$$\text{assign}(i) = \arg\min_c \| \mathbf{v}_i - \boldsymbol{\mu}_c \|_2$$

This partitions cities into $C$ groups based on graph geometry, not just Euclidean proximity.

**Step 3: Coarse-level aggregation**

For each cluster $c$, compute the mean feature:

$$\bar{\mathbf{h}}_c = \frac{\sum_{i \in \text{cluster}(c)} \mathbf{h}_i}{|\text{cluster}(c)|}$$

Apply a 2-layer MLP to the coarse features:

$$\hat{\mathbf{h}}_c = \text{MLP}_{\text{coarse}}(\bar{\mathbf{h}}_c) = \text{Linear}(\text{ReLU}(\text{Linear}(\bar{\mathbf{h}}_c)))$$

**Step 4: Broadcast back to fine level**

Each node receives its cluster's coarse representation:

$$\mathbf{h}_i^{\text{refined}} = \mathbf{h}_i + \hat{\mathbf{h}}_{\text{assign}(i)}$$

**Step 5: Local refinement**

$$\mathbf{Z} = \text{Linear}_{D \to D}\left( \text{MLP}_{\text{local}}(\mathbf{h}^{\text{refined}}) \right)$$

**TSP relevance:** In optimal TSP tours, nearby cities tend to be visited consecutively. The hierarchical approach first determines **which clusters to visit in which order** (coarse), then optimizes **the visit order within each cluster** (fine). This mirrors the divide-and-conquer structure of many exact TSP solvers (e.g., Lin-Kernighan).

**Parameters:** 82,944 (lightest model — no Chebyshev recurrence in the backbone)

---

## 4. Training Objective

All models are trained end-to-end with the same loss function.

### 4.1 Contrastive Loss

Forces embedding distances to mirror physical distances:

$$\mathcal{L}_{\text{contrastive}} = \frac{1}{N^2} \sum_{i,j} \left( \hat{d}_{ij}^{\text{emb}} - \hat{d}_{ij}^{\text{phys}} \right)^2$$

where $\hat{d}$ denotes min-max normalization within each instance:

$$\hat{d}_{ij} = \frac{d_{ij} - \min_{k,l} d_{kl}}{\max_{k,l} d_{kl} - \min_{k,l} d_{kl}}$$

- $d_{ij}^{\text{emb}} = \| \mathbf{z}_i - \mathbf{z}_j \|_2$ (embedding distance)
- $d_{ij}^{\text{phys}} = \| \mathbf{x}_i - \mathbf{x}_j \|_2$ (Euclidean distance)

**Intuition:** Cities that are far apart physically should be far apart in embedding space. This ensures the embedding preserves tour-relevant geometry.

### 4.2 Entropy Loss

Encourages sharp (decisive) edge probability distributions:

$$\mathcal{L}_{\text{entropy}} = \frac{1}{N} \sum_{i=1}^{N} H(\mathbf{p}_i)$$

where:

$$p_{ij} = \text{softmax}_j\left( e^{-\|\mathbf{z}_i - \mathbf{z}_j\|_2} \right), \quad H(\mathbf{p}_i) = -\sum_{j \neq i} p_{ij} \log p_{ij}$$

Low entropy means each node has a clear "next city" preference — critical for tour construction.

### 4.3 Combined Loss

$$\mathcal{L} = \mathcal{L}_{\text{contrastive}} + \lambda \cdot \mathcal{L}_{\text{entropy}}, \quad \lambda = 0.1$$

---

## 5. Decoding: From Embeddings to Tours

### 5.1 Embedding-Guided Nearest Neighbor

$$\text{score}(i, j) = (1 - \alpha) \cdot \hat{d}_{ij}^{\text{phys}} + \alpha \cdot \hat{d}_{ij}^{\text{emb}}, \quad \alpha = 0.3$$

The tour is constructed greedily: starting from node 0, always visit the unvisited node with lowest $\text{score}(i, j)$.

### 5.2 2-opt Refinement

The guided tour is then improved via 2-opt local search:

For all pairs $(i, j)$ with $1 \leq i < j \leq N$: if reversing the sub-tour $[\pi(i), \ldots, \pi(j)]$ reduces the total length, apply the reversal.

Repeat until no improving swap exists (local optimum).

---

## 6. Parameter Summary

| Model | Parameters | HK Features | HK Distance | GRU Update | Spectral Clustering |
|---|---|---|---|---|---|
| GNN | 100,736 | ✗ | ✗ | ✗ | ✗ |
| GAT | 100,736 | ✗ | ✗ | ✗ | ✗ |
| HK Feature GNN | 183,044 | ✓ | ✗ | ✗ | ✗ |
| HK Distance GNN | 596,105 | ✗ | ✓ | ✓ | ✗ |
| **HK Full** | **678,409** | **✓** | **✓** | **✓** | ✗ |
| HK Hierarchical | 82,944 | ✗ | ✗ | ✗ | ✓ |
