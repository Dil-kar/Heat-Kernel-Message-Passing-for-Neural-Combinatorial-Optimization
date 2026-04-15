"""
Heat Kernel Diffusion TSP — Trainer

Trains all 6 models (2 baselines + 4 HK variants) using contrastive
and structural losses. Saves checkpoints to dilli/checkpoints/.

Usage:
    python trainer.py                  # Train all models
    python trainer.py --models GNN GAT # Train specific models
    python trainer.py --epochs 100     # Override epochs
"""

import os
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from scipy.spatial.distance import pdist, squareform

from models import (
    create_model, ALL_MODELS, MODEL_LABELS,
    DEVICE, EMBEDDING_DIM
)


# ──────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────

SEED = 42
TRAIN_N = 50                  # Training graph size
NUM_INSTANCES = 256           # Total training instances
NUM_EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
SIGMA = 0.15                  # Gaussian kernel bandwidth
SAVE_FREQ = 10

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINTS_DIR = os.path.join(BASE_DIR, "checkpoints")
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ──────────────────────────────────────────────────────────
# Data Generation (self-contained)
# ──────────────────────────────────────────────────────────

def compute_distance_matrix(coords, metric='euclidean'):
    return squareform(pdist(coords, metric=metric)).astype(np.float32)


def compute_laplacian(dist_matrix, sigma=SIGMA):
    """Compute anisotropic Laplacian L = I - D^{-1/2} W D^{-1/2}."""
    W = np.exp(-dist_matrix**2 / (2 * sigma**2))
    np.fill_diagonal(W, 0)
    degrees = W.sum(axis=1)
    deg_inv_sqrt = np.zeros_like(degrees)
    deg_inv_sqrt[degrees > 0] = 1.0 / np.sqrt(degrees[degrees > 0])
    D_inv = np.diag(deg_inv_sqrt)
    L = np.eye(W.shape[0]) - D_inv @ W @ D_inv
    return L.astype(np.float32), W.astype(np.float32)


def generate_batch(n_nodes, batch_size, topology='uniform', seed=None):
    """Generate a batch of TSP instances as PyTorch tensors."""
    if seed is not None:
        np.random.seed(seed)

    all_c, all_d, all_l, all_w = [], [], [], []

    for _ in range(batch_size):
        if topology == 'uniform':
            coords = np.random.rand(n_nodes, 2).astype(np.float32)
        elif topology == 'clustered':
            n_cl = 5
            centers = np.random.rand(n_cl, 2)
            per = n_nodes // n_cl
            pts = []
            for ci, c in enumerate(centers):
                n_pts = per + (1 if ci < n_nodes - per * n_cl else 0)
                pts.append(c + np.random.randn(n_pts, 2) * 0.05)
            coords = np.clip(np.vstack(pts), 0, 1).astype(np.float32)
        elif topology == 'diagonal':
            coords = np.column_stack([
                np.linspace(0, 1, n_nodes) + np.random.randn(n_nodes) * 0.05,
                np.linspace(0, 1, n_nodes) + np.random.randn(n_nodes) * 0.05
            ]).clip(0, 1).astype(np.float32)
        elif topology == 'mixed':
            half = n_nodes // 2
            c1 = np.random.rand(half, 2) * 0.3 + 0.1
            c2 = np.random.rand(n_nodes - half, 2) * 0.3 + 0.6
            coords = np.vstack([c1, c2]).astype(np.float32)
        else:
            coords = np.random.rand(n_nodes, 2).astype(np.float32)

        dist = compute_distance_matrix(coords)
        L, W = compute_laplacian(dist)

        all_c.append(coords)
        all_d.append(dist)
        all_l.append(L)
        all_w.append(W)

    return {
        'coords': torch.tensor(np.array(all_c), device=DEVICE),
        'dist_matrix': torch.tensor(np.array(all_d), device=DEVICE),
        'laplacian': torch.tensor(np.array(all_l), device=DEVICE),
        'weight': torch.tensor(np.array(all_w), device=DEVICE),
    }


# ──────────────────────────────────────────────────────────
# Loss Functions
# ──────────────────────────────────────────────────────────

class ContrastiveLoss(nn.Module):
    """MSE between normalized embedding distances and physical distances."""

    def forward(self, embeddings, dist_matrix):
        B, N, D = embeddings.shape
        emb_dist = torch.cdist(embeddings, embeddings)

        d_min = dist_matrix.reshape(B, -1).min(1)[0].view(B, 1, 1)
        d_max = dist_matrix.reshape(B, -1).max(1)[0].view(B, 1, 1)
        dist_norm = (dist_matrix - d_min) / (d_max - d_min + 1e-10)

        e_min = emb_dist.reshape(B, -1).min(1)[0].view(B, 1, 1)
        e_max = emb_dist.reshape(B, -1).max(1)[0].view(B, 1, 1)
        emb_norm = (emb_dist - e_min) / (e_max - e_min + 1e-10)

        return F.mse_loss(emb_norm, dist_norm)


class EntropyLoss(nn.Module):
    """Minimize per-node edge decision entropy for sharper tours."""

    def forward(self, embeddings, dist_matrix=None):
        B, N, D = embeddings.shape
        emb_dist = torch.cdist(embeddings, embeddings)
        similarity = torch.exp(-emb_dist)

        mask = torch.eye(N, device=embeddings.device).unsqueeze(0).expand(B, -1, -1)
        logits = similarity * (1 - mask) + (-1e10) * mask
        probs = F.softmax(logits, dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)
        return entropy.mean()


class CombinedLoss(nn.Module):
    """L = L_contrastive + λ · L_entropy."""

    def __init__(self, lambda_entropy=0.1):
        super().__init__()
        self.contrastive = ContrastiveLoss()
        self.entropy = EntropyLoss()
        self.lam = lambda_entropy

    def forward(self, embeddings, dist_matrix):
        return self.contrastive(embeddings, dist_matrix) + \
               self.lam * self.entropy(embeddings)


# ──────────────────────────────────────────────────────────
# Training Loop
# ──────────────────────────────────────────────────────────

def train_single_model(model_type, num_epochs=NUM_EPOCHS, batch_size=BATCH_SIZE,
                       lr=LEARNING_RATE, n_nodes=TRAIN_N, verbose=True):
    """Train one model, return (model, loss_history)."""
    set_seed(SEED)

    model = create_model(model_type)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = CombinedLoss(lambda_entropy=0.1)

    checkpoint_path = os.path.join(CHECKPOINTS_DIR, f"{model_type}_latest.pth")
    best_path = os.path.join(CHECKPOINTS_DIR, f"{model_type}_best.pth")

    start_epoch = 0
    loss_history = []
    best_loss = float('inf')

    # Resume from checkpoint if exists
    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=DEVICE)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        loss_history = ckpt.get('loss_history', [])
        best_loss = min(loss_history) if loss_history else float('inf')
        if verbose:
            print(f"  Resumed from epoch {start_epoch}")

    if start_epoch >= num_epochs:
        if verbose:
            print(f"  Already trained for {num_epochs} epochs. Skipping.")
        return model, loss_history

    num_batches = max(1, NUM_INSTANCES // batch_size)

    if verbose:
        print(f"\n{'='*60}")
        print(f"Training {MODEL_LABELS[model_type]} ({model_type})")
        print(f"  N={n_nodes}, epochs={num_epochs}, batch={batch_size}, lr={lr}")
        print(f"  Device: {DEVICE}")
        print(f"{'='*60}")

    pbar = tqdm(range(start_epoch, num_epochs),
                desc=f"  {model_type}", disable=not verbose)

    for epoch in pbar:
        model.train()
        epoch_loss = 0.0

        for bi in range(num_batches):
            batch = generate_batch(n_nodes, batch_size,
                                   seed=SEED + epoch * 1000 + bi)

            embeddings = model(
                coords=batch['coords'],
                weight=batch['weight'],
                laplacian=batch['laplacian'],
                dist_matrix=batch['dist_matrix']
            )

            loss = criterion(embeddings, batch['dist_matrix'])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg = epoch_loss / num_batches
        loss_history.append(avg)
        pbar.set_postfix(loss=f"{avg:.6f}")

        # Save checkpoint
        if (epoch + 1) % SAVE_FREQ == 0 or (epoch + 1) == num_epochs:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss_history': loss_history,
            }, checkpoint_path)

        if avg < best_loss:
            best_loss = avg
            torch.save(model.state_dict(), best_path)

    if verbose:
        print(f"  Done. Final loss: {loss_history[-1]:.6f}\n")

    return model, loss_history


def train_all(model_list=None, **kwargs):
    """Train all (or selected) models. Returns dict of trained models."""
    if model_list is None:
        model_list = ALL_MODELS

    trained = {}
    for m in model_list:
        model, hist = train_single_model(m, **kwargs)
        trained[m] = model

    return trained


# ──────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train HK TSP models")
    parser.add_argument('--models', nargs='+', default=None,
                        help=f'Models to train. Default: all. Choices: {ALL_MODELS}')
    parser.add_argument('--epochs', type=int, default=NUM_EPOCHS)
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    parser.add_argument('--lr', type=float, default=LEARNING_RATE)
    parser.add_argument('--n_nodes', type=int, default=TRAIN_N)
    args = parser.parse_args()

    print("=" * 70)
    print("  Heat Kernel Diffusion TSP — Model Trainer")
    print("=" * 70)

    models_to_train = args.models if args.models else ALL_MODELS
    t0 = time.perf_counter()

    trained = train_all(
        model_list=models_to_train,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        n_nodes=args.n_nodes,
    )

    elapsed = time.perf_counter() - t0
    print(f"\n{'='*70}")
    print(f"  Training complete. {len(trained)} models trained in {elapsed:.1f}s")
    print(f"  Checkpoints -> {CHECKPOINTS_DIR}")
    print(f"{'='*70}")
