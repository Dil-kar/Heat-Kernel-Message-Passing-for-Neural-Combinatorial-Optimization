"""
Heat Kernel Diffusion TSP — Evaluation Suite (Experiments 7–10)

Uses trained checkpoints from trainer.py to run all paper experiments.

Usage:
    python evaluate.py               # Run all experiments (7-10)
    python evaluate.py --exp 7       # Run only experiment 7
    python evaluate.py --exp 9 10    # Run experiments 9 and 10
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch
import torch.nn.functional as F

from models import (
    create_model, ALL_MODELS, MODEL_LABELS, MODEL_COLORS,
    DEVICE, EMBEDDING_DIM
)
from trainer import (
    train_single_model, generate_batch, compute_distance_matrix,
    compute_laplacian, set_seed, SEED, CHECKPOINTS_DIR
)


# ──────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

DPI = 150


def get_plot_style():
    try:
        plt.style.use('seaborn-v0_8-darkgrid')
    except Exception:
        try:
            plt.style.use('seaborn-darkgrid')
        except Exception:
            plt.style.use('ggplot')


# ──────────────────────────────────────────────────────────
# Solvers (self-contained)
# ──────────────────────────────────────────────────────────

def nearest_neighbor_tour(dist_matrix, start=0):
    n = dist_matrix.shape[0]
    visited = {start}
    tour = [start]
    current = start
    total = 0.0
    for _ in range(n - 1):
        best_j, best_d = -1, float('inf')
        for j in range(n):
            if j not in visited and dist_matrix[current, j] < best_d:
                best_d = dist_matrix[current, j]
                best_j = j
        tour.append(best_j)
        visited.add(best_j)
        total += best_d
        current = best_j
    total += dist_matrix[current, start]
    return tour, total


def two_opt_improve(tour, dist_matrix, max_iters=1000):
    n = len(tour)
    tour = list(tour)
    improved = True
    it = 0
    while improved and it < max_iters:
        improved = False
        it += 1
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                a, b = tour[i - 1], tour[i]
                c, d = tour[j], tour[(j + 1) % n]
                if dist_matrix[a, c] + dist_matrix[b, d] < \
                   dist_matrix[a, b] + dist_matrix[c, d] - 1e-10:
                    tour[i:j+1] = reversed(tour[i:j+1])
                    improved = True
    length = sum(dist_matrix[tour[k], tour[(k+1) % n]] for k in range(n))
    return tour, length


def strong_baseline_tour(dist_matrix, k_starts=10, seed=0):
    n = dist_matrix.shape[0]
    rng = np.random.RandomState(seed)
    starts = rng.choice(n, size=min(k_starts, n), replace=False)
    best_tour, best_len = None, float('inf')
    for s in starts:
        t, l = nearest_neighbor_tour(dist_matrix, start=s)
        t2, l2 = two_opt_improve(t, dist_matrix)
        if l2 < best_len:
            best_tour, best_len = t2, l2
    return best_tour, best_len


def embedding_guided_tour(emb, dist_matrix, alpha=0.3, start=0):
    n = dist_matrix.shape[0]
    emb_dist = np.linalg.norm(emb[:, None, :] - emb[None, :, :], axis=2)
    dist_norm = dist_matrix / (dist_matrix.max() + 1e-10)
    emb_norm = emb_dist / (emb_dist.max() + 1e-10)
    combined = (1 - alpha) * dist_norm + alpha * emb_norm

    visited = {start}
    tour = [start]
    current = start
    for _ in range(n - 1):
        best_j, best_d = -1, float('inf')
        for j in range(n):
            if j not in visited and combined[current, j] < best_d:
                best_d = combined[current, j]
                best_j = j
        tour.append(best_j)
        visited.add(best_j)
        current = best_j
    length = sum(dist_matrix[tour[k], tour[(k+1) % n]] for k in range(n))
    return tour, length


# ──────────────────────────────────────────────────────────
# Model loading helper
# ──────────────────────────────────────────────────────────

def load_trained_models(model_list=None):
    """Load trained models from checkpoints, training if needed."""
    if model_list is None:
        model_list = ALL_MODELS

    trained = {}
    for mtype in model_list:
        print(f"  Loading {MODEL_LABELS[mtype]}...")
        model, _ = train_single_model(mtype, verbose=False)
        trained[mtype] = model
    return trained


def get_embeddings(model, coords_np, dist_np, L_np, W_np):
    """Get embeddings for a single instance."""
    model.eval()
    with torch.no_grad():
        emb = model(
            coords=torch.tensor(coords_np, device=DEVICE).unsqueeze(0),
            laplacian=torch.tensor(L_np, device=DEVICE).unsqueeze(0),
            weight=torch.tensor(W_np, device=DEVICE).unsqueeze(0),
            dist_matrix=torch.tensor(dist_np, device=DEVICE).unsqueeze(0),
        )
    return emb.squeeze(0).cpu().numpy()


def solve_with_model(model, coords_np, dist_np, L_np, W_np, alpha=0.3):
    """Run model → embedding → guided tour → 2-opt."""
    emb = get_embeddings(model, coords_np, dist_np, L_np, W_np)
    guided_tour, guided_len = embedding_guided_tour(emb, dist_np, alpha=alpha)
    tour_2opt, len_2opt = two_opt_improve(guided_tour, dist_np)
    return tour_2opt, len_2opt


# ══════════════════════════════════════════════════════════
#  EXPERIMENT 7: Size Generalization Ablation
# ══════════════════════════════════════════════════════════

def run_experiment_7(trained_models):
    """Test how models generalize across problem sizes N=20..500."""
    print("\n" + "=" * 70)
    print("  EXPERIMENT 7: Size Generalization")
    print("=" * 70)

    test_sizes = [20, 50, 100, 200, 300, 500]
    n_instances = 8
    rows = []

    for N in test_sizes:
        print(f"\n  N={N}", end="", flush=True)

        # Baselines
        bl_lens = []
        for i in range(n_instances):
            np.random.seed(SEED + N * 100 + i)
            coords = np.random.rand(N, 2).astype(np.float32)
            dist = compute_distance_matrix(coords)
            _, bl = strong_baseline_tour(dist, k_starts=10, seed=i)
            bl_lens.append(bl)
        avg_bl = np.mean(bl_lens)

        for mtype in ALL_MODELS:
            model = trained_models[mtype]
            model_lens = []
            for i in range(n_instances):
                np.random.seed(SEED + N * 100 + i)
                coords = np.random.rand(N, 2).astype(np.float32)
                dist = compute_distance_matrix(coords)
                L, W = compute_laplacian(dist)
                _, length = solve_with_model(model, coords, dist, L, W)
                model_lens.append(length)

            avg_len = np.mean(model_lens)
            gap = (avg_len - avg_bl) / avg_bl * 100
            rows.append({
                'N': N, 'model': mtype, 'label': MODEL_LABELS[mtype],
                'avg_length': avg_len, 'baseline_length': avg_bl,
                'gap_vs_2opt': gap,
            })
            print(f"  {mtype}:{gap:+.1f}%", end="", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'exp7_generalization.csv'), index=False)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    for mtype in ALL_MODELS:
        sub = df[df['model'] == mtype]
        ax.plot(sub['N'].values, sub['gap_vs_2opt'].values, 'o-',
                color=MODEL_COLORS[mtype], label=MODEL_LABELS[mtype],
                linewidth=2, markersize=6)

    ax.axhline(0, color='grey', linestyle='--', alpha=0.5, label='2-opt Baseline')
    ax.set_xlabel('Problem Size N', fontsize=12)
    ax.set_ylabel('Gap vs 2-opt (%)', fontsize=12)
    ax.set_title('Experiment 7: Size Generalization (Trained on N=50)', fontsize=14)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'exp7_generalization.png'), dpi=DPI)
    plt.close()

    print(f"\n  [OK] Results -> exp7_generalization.csv/png")
    return df


# ══════════════════════════════════════════════════════════
#  EXPERIMENT 8: Efficacy Suite
# ══════════════════════════════════════════════════════════

def run_experiment_8(trained_models):
    """Noise robustness, topology transfer, scalability."""
    print("\n" + "=" * 70)
    print("  EXPERIMENT 8: Efficacy Suite")
    print("=" * 70)

    rows = []

    # 8a: Noise robustness
    print("\n  8a: Noise Robustness")
    noise_sigmas = [0.0, 0.01, 0.05, 0.1]
    N = 50
    n_inst = 8

    for sigma in noise_sigmas:
        bl_lens = []
        for i in range(n_inst):
            np.random.seed(SEED + i)
            coords = np.random.rand(N, 2).astype(np.float32)
            coords_noisy = coords + np.random.randn(N, 2).astype(np.float32) * sigma
            coords_noisy = np.clip(coords_noisy, 0, 1)
            dist = compute_distance_matrix(coords_noisy)
            _, bl = strong_baseline_tour(dist, seed=i)
            bl_lens.append(bl)
        avg_bl = np.mean(bl_lens)

        for mtype in ALL_MODELS:
            model_lens = []
            for i in range(n_inst):
                np.random.seed(SEED + i)
                coords = np.random.rand(N, 2).astype(np.float32)
                coords_noisy = coords + np.random.randn(N, 2).astype(np.float32) * sigma
                coords_noisy = np.clip(coords_noisy, 0, 1)
                dist = compute_distance_matrix(coords_noisy)
                L, W = compute_laplacian(dist)
                _, length = solve_with_model(trained_models[mtype],
                                             coords_noisy, dist, L, W)
                model_lens.append(length)

            gap = (np.mean(model_lens) - avg_bl) / avg_bl * 100
            rows.append({
                'sub_exp': '8a_noise', 'param': sigma,
                'model': mtype, 'label': MODEL_LABELS[mtype],
                'gap_vs_2opt': gap,
            })
        print(f"    sigma={sigma:.2f} done")

    # 8b: Topology transfer
    print("  8b: Topology Transfer")
    topologies = ['uniform', 'clustered', 'diagonal', 'mixed']
    N = 50

    for topo in topologies:
        batch = generate_batch(N, n_inst, topology=topo, seed=SEED + 999)
        bl_lens = []
        for i in range(n_inst):
            d = batch['dist_matrix'][i].cpu().numpy()
            _, bl = strong_baseline_tour(d, seed=i)
            bl_lens.append(bl)
        avg_bl = np.mean(bl_lens)

        for mtype in ALL_MODELS:
            model_lens = []
            for i in range(n_inst):
                c = batch['coords'][i].cpu().numpy()
                d = batch['dist_matrix'][i].cpu().numpy()
                l = batch['laplacian'][i].cpu().numpy()
                w = batch['weight'][i].cpu().numpy()
                _, length = solve_with_model(trained_models[mtype], c, d, l, w)
                model_lens.append(length)

            gap = (np.mean(model_lens) - avg_bl) / avg_bl * 100
            rows.append({
                'sub_exp': '8b_topology', 'param': topo,
                'model': mtype, 'label': MODEL_LABELS[mtype],
                'gap_vs_2opt': gap,
            })
        print(f"    {topo} done")

    # 8c: Scalability
    print("  8c: Inference Scalability")
    scale_sizes = [20, 50, 100, 200, 500]

    for N in scale_sizes:
        np.random.seed(SEED)
        coords = np.random.rand(N, 2).astype(np.float32)
        dist = compute_distance_matrix(coords)
        L, W = compute_laplacian(dist)

        for mtype in ALL_MODELS:
            model = trained_models[mtype]
            model.eval()
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model(
                    coords=torch.tensor(coords, device=DEVICE).unsqueeze(0),
                    laplacian=torch.tensor(L, device=DEVICE).unsqueeze(0),
                    weight=torch.tensor(W, device=DEVICE).unsqueeze(0),
                    dist_matrix=torch.tensor(dist, device=DEVICE).unsqueeze(0),
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            rows.append({
                'sub_exp': '8c_scale', 'param': N,
                'model': mtype, 'label': MODEL_LABELS[mtype],
                'gap_vs_2opt': elapsed_ms,  # store time in gap column
            })
        print(f"    N={N} done")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'exp8_efficacy.csv'), index=False)

    # Plots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 8a: Noise
    ax = axes[0]
    sub_noise = df[df['sub_exp'] == '8a_noise']
    for m in ALL_MODELS:
        s = sub_noise[sub_noise['model'] == m]
        ax.plot(s['param'].values, s['gap_vs_2opt'].values, 'o-',
                color=MODEL_COLORS[m], label=MODEL_LABELS[m], linewidth=2)
    ax.set_xlabel('Noise σ')
    ax.set_ylabel('Gap vs 2-opt (%)')
    ax.set_title('8a: Noise Robustness')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # 8b: Topology
    ax = axes[1]
    sub_topo = df[df['sub_exp'] == '8b_topology']
    x = np.arange(len(topologies))
    width = 0.12
    for i, m in enumerate(ALL_MODELS):
        s = sub_topo[sub_topo['model'] == m]
        ax.bar(x + i * width, s['gap_vs_2opt'].values, width,
               color=MODEL_COLORS[m], label=MODEL_LABELS[m])
    ax.set_xticks(x + width * len(ALL_MODELS) / 2)
    ax.set_xticklabels(topologies, fontsize=9)
    ax.set_ylabel('Gap vs 2-opt (%)')
    ax.set_title('8b: Topology Transfer')
    ax.legend(fontsize=6)
    ax.grid(True, alpha=0.3, axis='y')

    # 8c: Scalability
    ax = axes[2]
    sub_scale = df[df['sub_exp'] == '8c_scale']
    for m in ALL_MODELS:
        s = sub_scale[sub_scale['model'] == m]
        ax.plot(s['param'].values, s['gap_vs_2opt'].values, 'o-',
                color=MODEL_COLORS[m], label=MODEL_LABELS[m], linewidth=2)
    ax.set_xlabel('Problem Size N')
    ax.set_ylabel('Inference Time (ms)')
    ax.set_title('8c: Inference Scalability')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    plt.suptitle('Experiment 8: Efficacy Suite', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'exp8_efficacy.png'), dpi=DPI)
    plt.close()

    print(f"  [OK] Results -> exp8_efficacy.csv/png")
    return df


# ══════════════════════════════════════════════════════════
#  EXPERIMENT 9: Message Passing Quality
# ══════════════════════════════════════════════════════════

def run_experiment_9(trained_models):
    """Over-smoothing (MAD), ERF, long-range detection."""
    print("\n" + "=" * 70)
    print("  EXPERIMENT 9: Message Passing Quality Diagnostics")
    print("=" * 70)

    N = 50
    np.random.seed(SEED)
    coords = np.random.rand(N, 2).astype(np.float32)
    dist = compute_distance_matrix(coords)
    L, W = compute_laplacian(dist)

    coords_t = torch.tensor(coords, device=DEVICE).unsqueeze(0)
    dist_t = torch.tensor(dist, device=DEVICE).unsqueeze(0)
    L_t = torch.tensor(L, device=DEVICE).unsqueeze(0)
    W_t = torch.tensor(W, device=DEVICE).unsqueeze(0)

    rows = []

    # 9a: Over-Smoothing Resistance (MAD)
    print("\n  9a: Over-Smoothing (MAD)")
    for mtype in ALL_MODELS:
        model = trained_models[mtype]
        model.eval()

        # Get intermediate layer representations
        with torch.no_grad():
            h = model.input_proj(coords_t) if hasattr(model, 'input_proj') else \
                model.encoder(coords_t) if hasattr(model, 'encoder') else coords_t
            mad_first = torch.cdist(h, h).mean().item()

            # Full forward for final representation
            out = model(coords=coords_t, weight=W_t, laplacian=L_t, dist_matrix=dist_t)
            mad_last = torch.cdist(out, out).mean().item()

        ratio = mad_last / (mad_first + 1e-10)
        rows.append({
            'sub_exp': '9a_mad', 'model': mtype, 'label': MODEL_LABELS[mtype],
            'mad_first': mad_first, 'mad_last': mad_last, 'ratio': ratio,
        })
        print(f"    {MODEL_LABELS[mtype]:<30s}  MAD ratio={ratio:.2f}")

    # 9b: Effective Receptive Field
    print("\n  9b: Effective Receptive Field")
    for mtype in ALL_MODELS:
        model = trained_models[mtype]
        model.eval()

        c_grad = coords_t.clone().detach().requires_grad_(True)
        out = model(coords=c_grad, weight=W_t, laplacian=L_t, dist_matrix=dist_t)
        target_node = 0
        out[0, target_node].sum().backward()
        grad = c_grad.grad[0].abs().sum(dim=-1)
        coverage = (grad > grad.max() * 0.01).float().mean().item() * 100

        rows.append({
            'sub_exp': '9b_erf', 'model': mtype, 'label': MODEL_LABELS[mtype],
            'coverage_pct': coverage,
        })
        print(f"    {MODEL_LABELS[mtype]:<30s}  ERF coverage={coverage:.1f}%")

    # 9c: Long-Range Detection (clustered bridge instances)
    print("\n  9c: Long-Range Detection")
    n_inst = 8
    N_lr = 50

    for mtype in ALL_MODELS:
        model_lens = []
        bl_lens = []
        for i in range(n_inst):
            np.random.seed(SEED + 5000 + i)
            # Two clusters with a bridge
            c1 = np.random.rand(N_lr // 2, 2) * 0.3 + np.array([0.15, 0.15])
            c2 = np.random.rand(N_lr // 2, 2) * 0.3 + np.array([0.65, 0.65])
            coords_b = np.vstack([c1, c2]).astype(np.float32)
            dist_b = compute_distance_matrix(coords_b)
            L_b, W_b = compute_laplacian(dist_b)

            _, bl = strong_baseline_tour(dist_b, seed=i)
            bl_lens.append(bl)

            _, length = solve_with_model(trained_models[mtype],
                                         coords_b, dist_b, L_b, W_b)
            model_lens.append(length)

        gap = (np.mean(model_lens) - np.mean(bl_lens)) / np.mean(bl_lens) * 100
        rows.append({
            'sub_exp': '9c_longrange', 'model': mtype,
            'label': MODEL_LABELS[mtype], 'gap_vs_2opt': gap,
        })
        print(f"    {MODEL_LABELS[mtype]:<30s}  bridge gap={gap:+.2f}%")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'exp9_msg_passing.csv'), index=False)

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 9a: MAD
    ax = axes[0]
    mad_data = df[df['sub_exp'] == '9a_mad']
    x = np.arange(len(mad_data))
    colors = [MODEL_COLORS[m] for m in mad_data['model']]
    ax.bar(x, mad_data['ratio'].values, color=colors, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(mad_data['label'].values, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('MAD Ratio (last/first)')
    ax.set_title('9a: Over-Smoothing Resistance')
    ax.grid(True, alpha=0.3, axis='y')

    # 9b: ERF
    ax = axes[1]
    erf_data = df[df['sub_exp'] == '9b_erf']
    x = np.arange(len(erf_data))
    colors = [MODEL_COLORS[m] for m in erf_data['model']]
    ax.bar(x, erf_data['coverage_pct'].values, color=colors, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(erf_data['label'].values, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('Gradient Coverage (%)')
    ax.set_title('9b: Effective Receptive Field')
    ax.grid(True, alpha=0.3, axis='y')

    # 9c: Long-range
    ax = axes[2]
    lr_data = df[df['sub_exp'] == '9c_longrange']
    x = np.arange(len(lr_data))
    colors = [MODEL_COLORS[m] for m in lr_data['model']]
    ax.bar(x, lr_data['gap_vs_2opt'].values, color=colors, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(lr_data['label'].values, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('Gap vs 2-opt (%)')
    ax.set_title('9c: Long-Range (Bridge) Detection')
    ax.axhline(0, color='grey', linestyle='--', alpha=0.5)
    ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle('Experiment 9: Message Passing Quality', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'exp9_msg_passing.png'), dpi=DPI)
    plt.close()

    print(f"  [OK] Results -> exp9_msg_passing.csv/png")
    return df


# ══════════════════════════════════════════════════════════
#  EXPERIMENT 10: Tour Route Visualization
# ══════════════════════════════════════════════════════════

def plot_tour(ax, coords, tour, title, color='#2980b9', tour_length=None):
    """Draw a TSP tour on an axis."""
    N = len(tour)
    for i in range(N):
        j = (i + 1) % N
        ax.plot([coords[tour[i], 0], coords[tour[j], 0]],
                [coords[tour[i], 1], coords[tour[j], 1]],
                '-', color=color, linewidth=1.2, alpha=0.7)

    ax.scatter(coords[:, 0], coords[:, 1], c='#2c3e50', s=25,
               zorder=5, edgecolors='white', linewidths=0.5)
    ax.scatter([coords[tour[0], 0]], [coords[tour[0], 1]],
               c='#e74c3c', s=60, zorder=6, marker='*')

    lbl = title
    if tour_length is not None:
        lbl += f'\n{tour_length:.3f}'
    ax.set_title(lbl, fontsize=9, fontweight='bold')
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])


def run_experiment_10(trained_models):
    """Solve TSP at multiple N and visualize tour routes."""
    print("\n" + "=" * 70)
    print("  EXPERIMENT 10: Tour Route Visualization")
    print("=" * 70)

    test_sizes = [20, 50, 100, 200]
    all_methods = ALL_MODELS + ['2-opt', 'NN']
    method_colors = {**MODEL_COLORS, '2-opt': '#95a5a6', 'NN': '#bdc3c7'}
    method_labels = {**MODEL_LABELS, '2-opt': '2-opt Baseline', 'NN': 'Nearest Neighbor'}

    rows = []

    # Per-N tour grids
    for N in test_sizes:
        print(f"\n  N={N}", end="", flush=True)

        np.random.seed(SEED + N)
        coords = np.random.rand(N, 2).astype(np.float32)
        dist = compute_distance_matrix(coords)
        L, W = compute_laplacian(dist)

        tours = {}

        # Baselines
        bl_tour, bl_len = strong_baseline_tour(dist, k_starts=10, seed=0)
        tours['2-opt'] = (bl_tour, bl_len)

        nn_tour, nn_len = nearest_neighbor_tour(dist)
        tours['NN'] = (nn_tour, nn_len)

        # Batch for statistics
        n_inst = 8
        batch_bl = []
        for i in range(n_inst):
            np.random.seed(SEED + N * 100 + i)
            c = np.random.rand(N, 2).astype(np.float32)
            d = compute_distance_matrix(c)
            _, bl = strong_baseline_tour(d, seed=i)
            batch_bl.append(bl)

        rows.append({'N': N, 'method': '2-opt', 'label': '2-opt Baseline',
                      'repr_length': bl_len, 'gap_vs_2opt': 0.0})
        rows.append({'N': N, 'method': 'NN', 'label': 'Nearest Neighbor',
                      'repr_length': nn_len,
                      'gap_vs_2opt': (nn_len - bl_len) / bl_len * 100})

        # Neural models
        for mtype in ALL_MODELS:
            tour, length = solve_with_model(trained_models[mtype],
                                            coords, dist, L, W)
            tours[mtype] = (tour, length)
            gap = (length - bl_len) / bl_len * 100
            print(f"  {mtype}:{gap:+.1f}%", end="", flush=True)

            # Batch stats
            model_lens = []
            for i in range(n_inst):
                np.random.seed(SEED + N * 100 + i)
                c = np.random.rand(N, 2).astype(np.float32)
                d = compute_distance_matrix(c)
                l, w = compute_laplacian(d)
                _, ml = solve_with_model(trained_models[mtype], c, d, l, w)
                model_lens.append(ml)

            avg_gap = (np.mean(model_lens) - np.mean(batch_bl)) / np.mean(batch_bl) * 100
            rows.append({'N': N, 'method': mtype, 'label': MODEL_LABELS[mtype],
                          'repr_length': length, 'gap_vs_2opt': avg_gap})

        # Plot route grid
        n_cols = len(all_methods)
        fig, axes = plt.subplots(1, n_cols, figsize=(3.2 * n_cols, 3.5))
        fig.suptitle(f'TSP Tour Comparison (N={N})', fontsize=14, fontweight='bold', y=1.02)

        for idx, m in enumerate(all_methods):
            t, l = tours[m]
            plot_tour(axes[idx], coords, t, method_labels[m],
                      color=method_colors[m], tour_length=l)

        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, f'exp10_routes_N{N}.png'),
                    dpi=DPI, bbox_inches='tight')
        plt.close()

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'exp10_routes.csv'), index=False)

    # Bar chart comparison
    fig, axes = plt.subplots(1, len(test_sizes), figsize=(4.5 * len(test_sizes), 5))
    if len(test_sizes) == 1:
        axes = [axes]

    for ax, N in zip(axes, test_sizes):
        sub = df[(df['N'] == N) & (df['method'].isin(ALL_MODELS))]
        x = np.arange(len(sub))
        colors = [MODEL_COLORS[m] for m in sub['method']]
        bars = ax.bar(x, sub['gap_vs_2opt'].values, color=colors, alpha=0.85, width=0.65)
        ax.axhline(0, color='#95a5a6', linewidth=2, linestyle='--', alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(sub['label'].values, rotation=30, ha='right', fontsize=8)
        ax.set_ylabel('Gap vs 2-opt (%)')
        ax.set_title(f'N = {N}', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        for bar, g in zip(bars, sub['gap_vs_2opt'].values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f'{g:+.1f}%', ha='center',
                    va='bottom' if g >= 0 else 'top', fontsize=7, fontweight='bold')

    plt.suptitle('Experiment 10: Tour Quality vs 2-opt', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'exp10_comparison.png'),
                dpi=DPI, bbox_inches='tight')
    plt.close()

    # Mega grid
    fig = plt.figure(figsize=(3.2 * len(all_methods), 3.5 * len(test_sizes)))
    gs = gridspec.GridSpec(len(test_sizes), len(all_methods), figure=fig,
                           hspace=0.35, wspace=0.25)

    for row, N in enumerate(test_sizes):
        np.random.seed(SEED + N)
        coords = np.random.rand(N, 2).astype(np.float32)
        dist = compute_distance_matrix(coords)
        L, W = compute_laplacian(dist)

        bl_t, bl_l = strong_baseline_tour(dist, k_starts=10, seed=0)
        nn_t, nn_l = nearest_neighbor_tour(dist)

        for col, m in enumerate(all_methods):
            ax = fig.add_subplot(gs[row, col])
            if m == '2-opt':
                t, l = bl_t, bl_l
            elif m == 'NN':
                t, l = nn_t, nn_l
            else:
                t, l = solve_with_model(trained_models[m], coords, dist, L, W)

            title = method_labels[m] if row == 0 else ''
            plot_tour(ax, coords, t, title, color=method_colors[m], tour_length=l)
            if col == 0:
                ax.set_ylabel(f'N={N}', fontsize=12, fontweight='bold',
                              rotation=0, labelpad=30)

    plt.suptitle('Heat Kernel TSP: Tour Routes Across Problem Sizes',
                 fontsize=16, fontweight='bold', y=1.01)
    plt.savefig(os.path.join(RESULTS_DIR, 'exp10_mega_grid.png'),
                dpi=DPI, bbox_inches='tight')
    plt.close()

    print(f"\n  [OK] Results -> exp10_routes.csv/png, exp10_comparison.png, exp10_mega_grid.png")
    return df


# ══════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="HK TSP Evaluation Suite")
    parser.add_argument('--exp', nargs='+', type=int, default=[7, 8, 9, 10],
                        help='Experiments to run (default: 7 8 9 10)')
    args = parser.parse_args()

    set_seed(SEED)
    get_plot_style()

    print("=" * 70)
    print("  Heat Kernel Diffusion TSP — Evaluation Suite")
    print(f"  Experiments: {args.exp}")
    print(f"  Device: {DEVICE}")
    print("=" * 70)

    # Load / train models
    print("\nLoading trained models...")
    trained = load_trained_models()

    t0 = time.perf_counter()

    if 7 in args.exp:
        run_experiment_7(trained)
    if 8 in args.exp:
        run_experiment_8(trained)
    if 9 in args.exp:
        run_experiment_9(trained)
    if 10 in args.exp:
        run_experiment_10(trained)

    elapsed = time.perf_counter() - t0
    print(f"\n{'='*70}")
    print(f"  All experiments complete in {elapsed:.1f}s")
    print(f"  Results -> {RESULTS_DIR}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
