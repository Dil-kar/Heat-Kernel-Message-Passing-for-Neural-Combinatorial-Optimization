# Experiments — Mathematical Formulation & Methodology

> Detailed mathematical description of Experiments 7–10, including metrics, protocols, and statistical methodology.

---

## Overview

All experiments evaluate models trained on **uniform random TSP-50** (50 cities, coordinates $\sim U[0,1]^2$, 50 epochs, batch size 32). The evaluation pipeline is:

$$\mathbf{X} \xrightarrow{\text{model}} \mathbf{Z} \xrightarrow{\text{guided NN}} \pi_{\text{init}} \xrightarrow{\text{2-opt}} \pi_{\text{final}}$$

The primary metric across all experiments is the **optimality gap** relative to a strong 2-opt baseline:

$$\text{Gap}(\%) = \frac{\mathcal{L}(\pi_{\text{model}}) - \mathcal{L}(\pi_{\text{2opt}})}{\mathcal{L}(\pi_{\text{2opt}})} \times 100$$

where $\mathcal{L}(\pi) = \sum_{i=1}^{N} \|\mathbf{x}_{\pi(i)} - \mathbf{x}_{\pi(i+1 \bmod N)}\|_2$ is the tour length.

**Strong 2-opt baseline** protocol: For each instance, run nearest-neighbor from $K=10$ random starting nodes, apply 2-opt to each, and keep the shortest. This gives a much stronger baseline than single-start 2-opt.

---

## Experiment 7: Size Generalization

### Research Question

> Can a model trained on $N=50$ generalize to unseen problem sizes without retraining?

This tests the **inductive bias** of each architecture — does the learned message passing transfer to different graph sizes?

### Protocol

**Test sizes:** $N \in \{20, 50, 100, 200, 300, 500\}$

**Per size $N$:**
1. Generate $M = 8$ random instances: $\mathbf{X}^{(m)} \sim U[0,1]^{N \times 2}$, $m = 1, \ldots, M$
2. For deterministic reproducibility, seed $= 42 + N \cdot 100 + m$
3. Compute baseline: $\bar{\ell}_{\text{bl}} = \frac{1}{M} \sum_m \mathcal{L}(\pi_{\text{2opt}}^{(m)})$
4. For each model $k$: $\bar{\ell}_k = \frac{1}{M} \sum_m \mathcal{L}(\pi_{k}^{(m)})$
5. Gap: $g_k(N) = \frac{\bar{\ell}_k - \bar{\ell}_{\text{bl}}}{\bar{\ell}_{\text{bl}}} \times 100\%$

### Mathematical Interpretation

For a model with $L$ message-passing layers and receptive radius $r$, the fraction of the graph "seen" by each node is:

$$\text{coverage}(N, r, L) \approx \min\left(1, \frac{(rL)^2 \pi}{N}\right)$$

For fixed $r$ and $L$:
- Small $N$: coverage $\approx 1$ (global view) → good performance
- Large $N$: coverage $\ll 1$ (local view only) → degraded performance

HK models augment $r$ by injecting multi-scale features, so their coverage degrades more slowly.

### What a Good Result Looks Like

- **Flat curve** across $N$ = strong generalization
- **Rising curve** = model overfits to $N=50$ structure
- **U-curve** = model has different failure modes at small and large $N$

---

## Experiment 8: Efficacy Suite

Three sub-experiments testing robustness, transferability, and computational cost.

### 8a: Noise Robustness

**Research question:** How sensitive is each model to coordinate perturbation?

**Protocol:**

For noise levels $\sigma \in \{0.0, 0.01, 0.05, 0.1\}$:

1. Generate base coordinates: $\mathbf{X}^{(m)} \sim U[0,1]^{N \times 2}$
2. Apply Gaussian perturbation: $\tilde{\mathbf{X}}^{(m)} = \text{clip}\left(\mathbf{X}^{(m)} + \boldsymbol{\epsilon}, 0, 1\right)$, where $\boldsymbol{\epsilon} \sim \mathcal{N}(0, \sigma^2 \mathbf{I})$
3. Solve TSP on the **noisy** coordinates with each model and the 2-opt baseline
4. Report gap as before

**Mathematical significance:**

The perturbation affects the graph Laplacian via the weight matrix:

$$\tilde{w}_{ij} = \exp\left(-\frac{\|\tilde{\mathbf{x}}_i - \tilde{\mathbf{x}}_j\|^2}{2\sigma_{\text{kernel}}^2}\right)$$

For small $\sigma$, the Taylor expansion gives:

$$\tilde{w}_{ij} \approx w_{ij} \cdot \exp\left(-\frac{(\mathbf{x}_i - \mathbf{x}_j)^\top (\epsilon_i - \epsilon_j)}{\sigma_{\text{kernel}}^2}\right) \cdot \exp\left(-\frac{\|\epsilon_i - \epsilon_j\|^2}{2\sigma_{\text{kernel}}^2}\right)$$

The first correction is $O(\sigma)$ and the second is $O(\sigma^2)$. Heat kernel methods inherit this perturbation through $e^{-t\tilde{\mathbf{L}}}$, but the exponential decay suppresses high-frequency noise at large $t$.

**What a good result looks like:**
- Flat gap across $\sigma$ = noise-invariant model
- Rising gap = model is sensitive to coordinate noise

### 8b: Topology Transfer

**Research question:** Can models trained on uniform random data handle structured distributions?

**Topologies tested:**

| Topology | Generation | Geometric Structure |
|---|---|---|
| Uniform | $\mathbf{x}_i \sim U[0,1]^2$ | None (random scatter) |
| Clustered | 5 Gaussian clusters, $\sigma_{\text{cl}} = 0.05$ | Dense local groups + sparse bridges |
| Diagonal | $\mathbf{x}_i$ along $y=x$ with $\sigma = 0.05$ | 1D manifold embedded in 2D |
| Mixed | Two separated blobs at $(0.25, 0.25)$ and $(0.75, 0.75)$ | Bimodal with gap |

**Protocol:** Generate $M=8$ instances per topology, evaluate all models, report gap vs 2-opt on each topology.

**Mathematical relevance to HK models:**

The Laplacian spectrum $\{\lambda_k\}$ changes dramatically across topologies:

- **Uniform:** Smooth spectrum, $\lambda_2 > 0$ (connected)
- **Clustered:** Small $\lambda_2$ (Fiedler value), clear spectral gap at $\lambda_{C+1}$ where $C$ is the number of clusters
- **Diagonal:** Eigenvalues follow a 1D diffusion pattern
- **Mixed:** $\lambda_2 \approx 0$ (nearly disconnected), large gap to $\lambda_3$

Models that learn from the spectral structure (HK models) should adapt to these different spectra more naturally than fixed-adjacency GNNs.

### 8c: Inference Scalability

**Research question:** How does wall-clock inference time scale with problem size?

**Protocol:**

For $N \in \{20, 50, 100, 200, 500\}$:

1. Generate one instance (deterministic seed)
2. Compute $\mathbf{L}$ and $\mathbf{W}$
3. Time the **forward pass only** (no tour construction): $t = \text{timer}(\text{model}(\mathbf{X}, \mathbf{L}, \mathbf{W}))$

**Theoretical complexity:**

| Model | Dominant Operation | Complexity |
|---|---|---|
| GNN | Matrix multiply $\hat{\mathbf{A}} \mathbf{H}$ | $O(L \cdot N^2 \cdot D)$ |
| GAT | Attention logits $e_{ij}$ | $O(L \cdot N^2 \cdot H \cdot D)$ |
| HK Features | Chebyshev recurrence | $O(K \cdot N^2 \cdot D) + O(L \cdot N^2 \cdot D)$ |
| HK Distance | HK distance matrix | $O(S \cdot K \cdot N^3) + O(L \cdot N^2 \cdot D)$ |
| HK Full | Both above | $O(S \cdot K \cdot N^3) + O(K \cdot N^2 \cdot D)$ |
| HK Hierarchical | Eigendecomposition | $O(N^3) + O(C \cdot D)$ |

The $N^3$ term in HK Distance/Full comes from computing $\mathbf{K}_{t_s} = e^{-t_s \mathbf{L}} \mathbf{I}_N$ (applying kernel to $N$ basis vectors), then computing pairwise L2 distances on the resulting $N \times N$ matrix.

---

## Experiment 9: Message Passing Quality Diagnostics

The most theoretically important experiment — directly probes the **internal representations** of each model.

### 9a: Over-Smoothing Resistance (MAD)

**Research question:** Do node representations become indistinguishable after deep message passing?

**Mean Average Distance (MAD):**

$$\text{MAD}(\mathbf{H}) = \frac{1}{N(N-1)} \sum_{i \neq j} \|\mathbf{h}_i - \mathbf{h}_j\|_2$$

This measures the average pairwise distance between all node representations.

**Protocol:**

1. Compute $\text{MAD}_{\text{first}} = \text{MAD}(\mathbf{h}^{(0)})$ after the input projection layer
2. Compute $\text{MAD}_{\text{last}} = \text{MAD}(\mathbf{Z})$ after the full model
3. Report the **MAD ratio**: $\rho = \frac{\text{MAD}_{\text{last}}}{\text{MAD}_{\text{first}}}$

**Interpretation:**

| $\rho$ | Meaning |
|---|---|
| $\rho \ll 1$ | **Over-smoothing**: representations collapsed |
| $\rho \approx 1$ | No change in diversity |
| $\rho > 1$ | **Diversity amplification**: model creates more distinct representations |
| $\rho \gg 1$ | Strong anti-smoothing: nodes are well-separated |

**Why over-smoothing matters for TSP:**

In the over-smoothing limit, all node embeddings converge to the same vector:

$$\lim_{L \to \infty} (\hat{\mathbf{A}})^L \mathbf{H}^{(0)} = \mathbf{v}_1 \mathbf{v}_1^\top \mathbf{H}^{(0)}$$

where $\mathbf{v}_1$ is the leading eigenvector of $\hat{\mathbf{A}}$. If all embeddings are identical, the guided nearest-neighbor decoder degenerates to random nearest-neighbor — losing all learned structure.

**Theoretical analysis for HK Distance model:**

The GRU update with temperature $\tau$ creates an effective "attention radius" $r_{\text{eff}} \approx \sqrt{\tau}$ in HK distance space. Nodes outside this radius receive exponentially suppressed messages:

$$\alpha_{ij} \propto \exp(-d_{\text{HK}}(i,j) / \tau) \to 0 \quad \text{for } d_{\text{HK}}(i,j) \gg \tau$$

This **locality in HK space** (not Euclidean space) prevents the uniform mixing that causes over-smoothing.

### 9b: Effective Receptive Field (ERF)

**Research question:** What fraction of input nodes influence a given output node?

**Definition (adapted from Luo et al., 2016):**

For a target node $t$, the ERF is the set of nodes whose input perturbation affects $t$'s output:

$$\text{ERF}(t) = \left\{ i : \left\| \frac{\partial \mathbf{z}_t}{\partial \mathbf{x}_i} \right\|_1 > \epsilon \cdot \max_j \left\| \frac{\partial \mathbf{z}_t}{\partial \mathbf{x}_j} \right\|_1 \right\}$$

with threshold $\epsilon = 0.01$ (1% of max gradient).

**Protocol:**

1. Enable gradients on input coordinates: $\mathbf{X}.\text{requires\_grad} = \text{True}$
2. Forward pass: $\mathbf{Z} = f_\theta(\mathbf{X}, \mathbf{L}, \mathbf{W})$
3. Backward pass from target node $t=0$: $\text{backward}(\sum_d z_{t,d})$
4. Compute gradient magnitude per node: $g_i = \sum_d \left| \frac{\partial z_{t,d}}{\partial x_{i,d}} \right|$
5. Coverage: $\text{ERF\%} = \frac{|\{i : g_i > 0.01 \cdot \max_j g_j\}|}{N} \times 100\%$

**Why this matters:**

For TSP, the optimal tour decision at node $t$ depends on the **global** distribution of all cities. A model with narrow ERF can only make locally-informed decisions, potentially creating crossing edges.

However, the relationship between ERF and tour quality is **non-monotonic**:
- Too narrow (2%): misses long-range dependencies
- Too broad (98%): dilutes local structure (the "attention soup" problem)
- **Ideal:** concentrates on geometrically relevant nodes

### 9c: Long-Range Detection (Bridge Instances)

**Research question:** Can models detect inter-cluster connections in bimodal distributions?

**Instance generation:**

$$\text{Cluster 1:} \quad \mathbf{x}_i \sim U[0.15, 0.45]^2, \quad i = 1, \ldots, N/2$$
$$\text{Cluster 2:} \quad \mathbf{x}_i \sim U[0.65, 0.95]^2, \quad i = N/2+1, \ldots, N$$

The **bridge** is the pair of inter-cluster edges connecting the two groups. An optimal tour must cross this bridge exactly twice.

**Protocol:**

1. Generate $M = 8$ bridge instances at $N = 50$
2. For each model, solve and compute gap vs strong 2-opt baseline
3. A model that detects the bridge will route efficiently between clusters

**Mathematical challenge:**

In the Gaussian kernel with $\sigma = 0.15$, the inter-cluster weight is:

$$w_{\text{bridge}} \approx \exp\left(-\frac{(0.5)^2}{2(0.15)^2}\right) \approx \exp(-5.56) \approx 0.004$$

This is **250× weaker** than typical intra-cluster weights ($w \approx 1.0$). The bridge edge is nearly invisible in the adjacency matrix.

For heat kernel methods, the diffusion at large $t$ amplifies this weak signal:

$$(e^{-t\mathbf{L}})_{\text{bridge}} \sim e^{-t\lambda_2} \cdot \text{(Fiedler component)}$$

Since $\lambda_2$ is small for nearly-disconnected graphs, the bridge signal persists at large $t$ even though it's weak at small $t$. Multi-scale diffusion can detect it by comparing local ($t = 0.5$) and global ($t = 10$) heat signatures.

---

## Experiment 10: Tour Route Visualization

### Research Question

> What do the actual tour routes look like? Are there qualitative differences between models?

### Protocol

**Test sizes:** $N \in \{20, 50, 100, 200\}$

For each size:
1. Generate one deterministic instance (seed $= 42 + N$)
2. Solve with all 6 models + NN baseline + 2-opt baseline
3. Plot tour routes side-by-side for visual comparison
4. Additionally, generate $M = 8$ random instances for statistical gap computation

### Visualization: Tour Route Grid

For each instance, an $8$-column figure shows:

| Column | Method | What to look for |
|---|---|---|
| 1–6 | Neural models | Crossing edges, detours, cluster connectivity |
| 7 | 2-opt baseline | The "gold standard" local optimum |
| 8 | Nearest neighbor | Greedy baseline — typically has crossing edges |

### Visualization: Gap Bar Chart

For each $N$, a grouped bar chart shows the gap vs 2-opt for all neural models. Bars below 0% indicate the model **beats** the 2-opt baseline on that particular random seed.

### Mega Grid

A $4 \times 8$ grid combining all sizes and methods, with:
- Rows: $N = 20, 50, 100, 200$ (increasing complexity)
- Columns: all 8 methods
- Each cell shows the tour route with tour length annotation

### What to Look For

**Crossing edges:** In an optimal planar TSP tour, no edges cross. Models with good geometric understanding produce crossing-free tours.

$$\text{crossing}(e_1, e_2) \iff \text{segments } (\mathbf{x}_a, \mathbf{x}_b) \text{ and } (\mathbf{x}_c, \mathbf{x}_d) \text{ intersect}$$

**Detours:** Unnecessary long edges between distant nodes, indicating the model failed to find a shorter local connection.

**Cluster connectivity:** In clustered instances, the optimal tour visits all nodes in a cluster before moving to the next. Models with poor long-range detection may "jump" between clusters unnecessarily.

---

## Statistical Methodology

### Reproducibility

- All random seeds are deterministic: `seed = 42 + N * 100 + instance_id`
- Models are loaded from checkpoints (not retrained) for evaluation
- Results are saved as CSVs for post-hoc analysis

### Instance Count

$M = 8$ instances per configuration. This is small but sufficient for:
- Qualitative comparison (visual tours)
- Relative ranking between models
- Detecting large-effect differences ($>1\%$ gap)

For publication-grade results, increase to $M = 100+$ and report confidence intervals.

### Baseline Strength

The 10-start 2-opt baseline is intentionally strong to avoid inflated improvements:

$$\pi_{\text{baseline}} = \arg\min_{s \in S} \text{2opt}\left(\text{NN}(\mathbf{D}, \text{start}=s)\right), \quad |S| = 10$$

This is approximately 3–5% from optimal for $N \leq 200$ (verified against Concorde for small instances).

### Gap Interpretation Guide

| Gap Range | Interpretation |
|---|---|
| $< 0\%$ | Model beats 2-opt (rare — indicates better local minimum found) |
| $0–2\%$ | Excellent — neural guidance finds high-quality initializations |
| $2–5\%$ | Good — embedding captures meaningful geometric structure |
| $5–10\%$ | Moderate — embeddings are useful but noisy |
| $> 10\%$ | Poor — comparable to unguided nearest-neighbor |
