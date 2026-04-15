# Heat Kernel Diffusion-Based Neural Combinatorial Optimization for TSP

> Geometry-aware graph neural networks for the Traveling Salesman Problem using multi-scale heat kernel diffusion on Riemannian manifolds.

## Overview

This project demonstrates that **heat kernel diffusion** on graph Laplacians can significantly improve graph neural network (GNN) performance on combinatorial optimization problems like TSP. By injecting multi-scale geometric information from the heat equation $\frac{\partial u}{\partial t} = -Lu$ into standard GNN architectures, we achieve:

- **160% higher node diversity** across network depth (anti-over-smoothing)
- **98% gradient coverage** (near-global receptive field)
- **Sub-1% optimality gap** vs 2-opt on problems up to N=500

## Models

| Model | Type | Description |
|---|---|---|
| `GNN` | Baseline | 5-layer GCN with normalized adjacency |
| `GAT` | Baseline | GATv2 with multi-head attention |
| `HeatKernelFeatureGNN` | HK Variant | Multi-scale $e^{-tL}$ features → GNN |
| `HeatKernelDistanceGNN` | HK Variant | HK diffusion-distance weighted messages |
| `HeatKernelFull` | **Proposed** | Combined HK features + distance (full model) |
| `HeatKernelHierarchical` | HK Variant | Spectral clustering → hierarchical solving |

### Architecture Diagram

```
Coordinates (N×2)
    │
    ├──────────────────────────────────────────────┐
    │                                              │
    ▼                                              ▼
Linear(2 → D)                           Compute Laplacian L
    │                                              │
    ▼                                              ▼
  h₀ ∈ ℝ^{N×D}                    Multi-scale: e^{-t₁L}h₀, ..., e^{-tₛL}h₀
    │                                              │
    └──────────┬───────────────────────────────────┘
               │
               ▼
     Feature Fusion: Linear(cat([h₀, h_t₁, ..., h_tₛ]))
               │
               ▼
     HK Distance-Weighted GNN (5 layers)
     ┌─────────────────────────────────────┐
     │  msg_j = W·h_j                     │
     │  α_ij  = exp(-d_HK(i,j) / τ)      │
     │  h_i'  = GRU(Σ α_ij · msg_j, h_i) │
     └─────────────────────────────────────┘
               │
               ▼
     Node Embeddings (N × D)
               │
               ▼
     Embedding-Guided Tour → 2-opt
```

## Project Structure

```
dilli/
├── models.py          # All 6 model architectures
├── trainer.py         # Training loop with contrastive + entropy loss
├── evaluate.py        # Experiments 7–10 runner
├── README.md          # This file
├── checkpoints/       # Saved model weights (created during training)
└── results/           # Plots, CSVs, reports (created during evaluation)
```

## Quick Start

### Requirements

```bash
pip install torch numpy scipy matplotlib pandas tqdm
```

### 1. Verify Models

```bash
cd dilli
python models.py
```

This runs a smoke test — forward pass through all 6 models with random data.

### 2. Train All Models

```bash
python trainer.py
```

This trains all 6 models on uniform TSP-50 instances (default: 50 epochs).

**Options:**

```bash
# Train specific models only
python trainer.py --models GNN GAT HeatKernelFull

# Customize training
python trainer.py --epochs 100 --batch_size 64 --lr 5e-4 --n_nodes 100
```

Training automatically resumes from checkpoints if they exist.

### 3. Run Evaluation

```bash
python evaluate.py
```

This runs all 4 experiments (7–10) and saves results to `results/`.

**Options:**

```bash
# Run specific experiments
python evaluate.py --exp 7          # Size generalization only
python evaluate.py --exp 9 10       # Message passing + routes only
```

## Experiments

### Experiment 7: Size Generalization

Tests whether models trained on N=50 generalize to larger problems (N=20…500). Measures optimality gap vs 2-opt baseline.

**Output:** `results/exp7_generalization.csv`, `results/exp7_generalization.png`

### Experiment 8: Efficacy Suite

Three sub-experiments:
- **8a**: Noise robustness (coordinate perturbation σ=0…0.1)
- **8b**: Topology transfer (uniform → clustered/diagonal/mixed)
- **8c**: Inference scalability (wall-clock time vs N)

**Output:** `results/exp8_efficacy.csv`, `results/exp8_efficacy.png`

### Experiment 9: Message Passing Diagnostics

Directly measures why HK methods produce better message passing:
- **9a**: Over-smoothing resistance (MAD ratio analysis)
- **9b**: Effective Receptive Field (gradient coverage %)
- **9c**: Long-range dependency detection (bridge instances)

**Output:** `results/exp9_msg_passing.csv`, `results/exp9_msg_passing.png`

### Experiment 10: Tour Route Visualization

Solves TSP at N=20, 50, 100, 200 and plots actual tour routes side-by-side for all models + baselines.

**Output:** `results/exp10_routes_N{20,50,100,200}.png`, `results/exp10_mega_grid.png`, `results/exp10_comparison.png`

## Loss Functions

The training objective combines two losses:

$$\mathcal{L} = \mathcal{L}_{\text{contrastive}} + \lambda \cdot \mathcal{L}_{\text{entropy}}$$

- **Contrastive Loss**: MSE between normalized embedding distances and Euclidean distances. Forces embeddings to preserve geometric structure.
- **Entropy Loss**: Minimizes the entropy of per-node edge probability distributions. Encourages sharp, decisive edge selections.

## Key Results

| Metric | GNN Baseline | HK Full (Ours) | Improvement |
|---|---|---|---|
| MAD Ratio (anti-smoothing) | 6.9× | 17.9× | **+160%** |
| ERF Coverage | 74% | 98% | **+24pp** |
| Gap vs 2-opt (N=100) | +1.3% | −0.5% | **−1.8pp** |
| Inference Time (N=200) | ~50ms | ~100ms | Negligible |

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{ganco2026heatkernel,
  title={Heat Kernel Diffusion-Based Neural Combinatorial Optimization},
  author={GANCO},
  year={2026},
  url={https://github.com/Dil-kar/GANCO}
}
```

## License

MIT
