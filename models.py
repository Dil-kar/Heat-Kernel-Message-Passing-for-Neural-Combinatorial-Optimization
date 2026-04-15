"""
Heat Kernel Diffusion-Based Neural Combinatorial Optimization — Model Zoo

All models for TSP node embedding:

Baselines:
  1. StandardGNN — 5-layer message-passing GCN
  2. GAT — Multi-head Graph Attention Network (GATv2)

Heat Kernel Methods:
  3. HeatKernelFeatureGNN — Multi-scale HK feature extraction → GNN
  4. HeatKernelDistanceGNN — HK diffusion-distance weighted message passing
  5. HeatKernelFull — Combined HK features + HK distance weighting
  6. HeatKernelHierarchical — HK spectral clustering + hierarchical solving

All models: (coords, laplacian, weight, dist_matrix) → node_embeddings ∈ ℝ^{N×D}
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.special import iv as bessel_iv


# ──────────────────────────────────────────────────────────
# Configuration defaults (can be overridden via constructor)
# ──────────────────────────────────────────────────────────
EMBEDDING_DIM = 128
NUM_LAYERS = 5
NUM_HEADS = 8
CHEBYSHEV_ORDER = 15
DIFFUSION_TIMES = [0.5, 2.0, 5.0, 10.0]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ══════════════════════════════════════════════════════════
#  SHARED COMPONENTS
# ══════════════════════════════════════════════════════════

class ChebyshevHeatKernel(nn.Module):
    """
    Chebyshev polynomial approximation of e^{-tL} applied to features.
    Complexity: O(K·N²) per diffusion time.
    """

    def __init__(self, K: int = CHEBYSHEV_ORDER):
        super().__init__()
        self.K = K

    def _compute_chebyshev_coeffs(self, t: torch.Tensor) -> list[torch.Tensor]:
        t_np = t.detach().cpu().numpy()
        coeffs = []
        for k in range(self.K):
            c_k = 2.0 * bessel_iv(k, -t_np) * np.exp(-t_np)
            if k == 0:
                c_k = c_k / 2.0
            coeffs.append(torch.tensor(c_k, dtype=torch.float32, device=t.device))
        return coeffs

    def forward(self, L: torch.Tensor, h0: torch.Tensor,
                t: torch.Tensor) -> torch.Tensor:
        """
        Apply e^{-tL}h0 via Chebyshev approximation.
        Args:
            L: (B, N, N) Laplacian
            h0: (B, N, D) initial features
            t: scalar diffusion time
        Returns:
            (B, N, D) diffused features
        """
        B, N, _ = L.shape
        I = torch.eye(N, device=L.device).unsqueeze(0).expand(B, -1, -1)
        L_tilde = L - I

        coeffs = self._compute_chebyshev_coeffs(t)

        T_prev = h0
        T_curr = torch.bmm(L_tilde, h0)

        result = coeffs[0].view(-1, 1, 1) * T_prev
        if len(coeffs) > 1:
            result = result + coeffs[1].view(-1, 1, 1) * T_curr

        for k in range(2, self.K):
            T_next = 2.0 * torch.bmm(L_tilde, T_curr) - T_prev
            result = result + coeffs[k].view(-1, 1, 1) * T_next
            T_prev = T_curr
            T_curr = T_next

        return result

    def forward_multiscale(self, L: torch.Tensor, h0: torch.Tensor,
                           times: torch.Tensor) -> torch.Tensor:
        """
        Compute multi-scale diffusion with cached Chebyshev recurrence.
        Returns: (S, B, N, D)
        """
        B, N, _ = L.shape
        I = torch.eye(N, device=L.device).unsqueeze(0).expand(B, -1, -1)
        L_tilde = L - I

        T_seq = [h0, torch.bmm(L_tilde, h0)]
        for k in range(2, self.K):
            T_next = 2.0 * torch.bmm(L_tilde, T_seq[-1]) - T_seq[-2]
            T_seq.append(T_next)

        S = len(times)
        result = torch.zeros((S, B, N, h0.shape[2]), device=L.device)
        for s in range(S):
            coeffs = self._compute_chebyshev_coeffs(times[s])
            res_s = coeffs[0].view(-1, 1, 1) * T_seq[0]
            if len(coeffs) > 1:
                res_s += coeffs[1].view(-1, 1, 1) * T_seq[1]
            for k in range(2, self.K):
                res_s += coeffs[k].view(-1, 1, 1) * T_seq[k]
            result[s] = res_s

        return result


# ══════════════════════════════════════════════════════════
#  BASELINE 1: Standard GNN (GCN-style)
# ══════════════════════════════════════════════════════════

class GNNLayer(nn.Module):
    """Single GCN-style message-passing layer."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)

    def forward(self, x: torch.Tensor, A_norm: torch.Tensor) -> torch.Tensor:
        h = torch.bmm(A_norm, x)
        h = self.linear(h)
        B, N, D = h.shape
        h = self.bn(h.reshape(B * N, D)).reshape(B, N, D)
        h = F.relu(h)
        return h


class StandardGNN(nn.Module):
    """
    5-layer GCN with symmetric normalized adjacency.
    Baseline for POMO / Sym-NCO style message passing.
    """

    def __init__(self, in_dim: int = 2, hidden_dim: int = EMBEDDING_DIM,
                 out_dim: int = EMBEDDING_DIM, num_layers: int = NUM_LAYERS):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [GNNLayer(hidden_dim, hidden_dim) for _ in range(num_layers)]
        )
        self.output_proj = nn.Linear(hidden_dim, out_dim)
        self.name = "GNN"

    def _compute_normalized_adj(self, W: torch.Tensor) -> torch.Tensor:
        degrees = W.sum(dim=-1)
        deg_inv_sqrt = torch.zeros_like(degrees)
        mask = degrees > 0
        deg_inv_sqrt[mask] = 1.0 / torch.sqrt(degrees[mask])
        D_inv_sqrt = torch.diag_embed(deg_inv_sqrt)
        return torch.bmm(torch.bmm(D_inv_sqrt, W), D_inv_sqrt)

    def forward(self, coords: torch.Tensor,
                weight: torch.Tensor, **kwargs) -> torch.Tensor:
        A_norm = self._compute_normalized_adj(weight)
        h = self.input_proj(coords)
        for layer in self.layers:
            h = layer(h, A_norm) + h  # residual
        return self.output_proj(h)


# ══════════════════════════════════════════════════════════
#  BASELINE 2: Graph Attention Network (GATv2)
# ══════════════════════════════════════════════════════════

class GATv2Layer(nn.Module):
    """
    GATv2 attention layer (Brody et al., 2022).
    Computes dynamic attention: α_ij = a^T LeakyReLU(W[h_i || h_j])
    """

    def __init__(self, in_dim: int, out_dim: int, n_heads: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = out_dim // n_heads
        assert out_dim % n_heads == 0

        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a = nn.Parameter(torch.randn(n_heads, self.head_dim))
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)
        self.bn = nn.BatchNorm1d(out_dim)

    def forward(self, x: torch.Tensor, A_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: (B, N, in_dim)
            A_mask: (B, N, N) optional adjacency mask
        Returns:
            (B, N, out_dim)
        """
        B, N, _ = x.shape
        H = self.n_heads
        D = self.head_dim

        h = self.W(x).view(B, N, H, D)  # (B, N, H, D)

        # GATv2: apply shared attention to concatenation
        h_i = h.unsqueeze(2).expand(B, N, N, H, D)  # (B, N, N, H, D)
        h_j = h.unsqueeze(1).expand(B, N, N, H, D)

        # a^T LeakyReLU(h_i + h_j)  — GATv2 uses sum instead of concat
        e = self.leaky_relu(h_i + h_j)  # (B, N, N, H, D)
        attn_logits = (e * self.a.view(1, 1, 1, H, D)).sum(dim=-1)  # (B, N, N, H)

        # Mask out non-edges if adjacency provided
        if A_mask is not None:
            mask = (A_mask == 0).unsqueeze(-1).expand_as(attn_logits)
            attn_logits = attn_logits.masked_fill(mask, float('-inf'))

        # Mask self-loops
        eye = torch.eye(N, device=x.device, dtype=torch.bool).unsqueeze(0).unsqueeze(-1)
        attn_logits = attn_logits.masked_fill(eye, float('-inf'))

        attn = F.softmax(attn_logits, dim=2)  # (B, N, N, H)
        attn = self.dropout(attn)

        # Aggregate: weighted sum of neighbor features
        # h_j: (B, N, N, H, D), attn: (B, N, N, H)
        out = (attn.unsqueeze(-1) * h_j).sum(dim=2)  # (B, N, H, D)
        out = out.reshape(B, N, H * D)

        out = self.bn(out.reshape(B * N, -1)).reshape(B, N, -1)
        return F.elu(out)


class GAT(nn.Module):
    """
    Multi-layer Graph Attention Network (GATv2).
    For complete TSP graphs this implements full N×N attention.
    """

    def __init__(self, in_dim: int = 2, hidden_dim: int = EMBEDDING_DIM,
                 out_dim: int = EMBEDDING_DIM, num_layers: int = NUM_LAYERS,
                 n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.name = "GAT"
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(GATv2Layer(hidden_dim, hidden_dim,
                                          n_heads=n_heads, dropout=dropout))
        self.output_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, coords: torch.Tensor,
                weight: torch.Tensor = None, **kwargs) -> torch.Tensor:
        """
        Args:
            coords: (B, N, 2)
            weight: (B, N, N) optional adjacency for masking
        Returns:
            (B, N, out_dim)
        """
        h = self.input_proj(coords)
        for layer in self.layers:
            h = layer(h, A_mask=weight) + h  # residual
        return self.output_proj(h)


# ══════════════════════════════════════════════════════════
#  HK MODEL 1: Heat Kernel Feature Extraction → GNN
# ══════════════════════════════════════════════════════════

class HeatKernelFeatureGNN(nn.Module):
    """
    Multi-scale HK features as front-end, standard GNN as backbone.

    Pipeline:
        (1) h0 = Linear(coords)
        (2) h_ti = e^{-ti·L} h0  for each diffusion time ti
        (3) h = Linear( cat([h0, h_t1, …, h_tS]) )
        (4) h = GNN(h, A_norm)
    """

    def __init__(self, in_dim: int = 2, hidden_dim: int = EMBEDDING_DIM,
                 out_dim: int = EMBEDDING_DIM, num_layers: int = NUM_LAYERS,
                 diffusion_times: list | None = None,
                 chebyshev_order: int = CHEBYSHEV_ORDER):
        super().__init__()
        self.name = "HeatKernelFeatureGNN"

        if diffusion_times is None:
            diffusion_times = DIFFUSION_TIMES
        self.num_scales = len(diffusion_times)

        self.log_times = nn.Parameter(
            torch.log(torch.tensor(diffusion_times, dtype=torch.float32))
        )
        self.chebyshev = ChebyshevHeatKernel(K=chebyshev_order)
        self.input_proj = nn.Linear(in_dim, hidden_dim)

        self.feature_fusion = nn.Sequential(
            nn.Linear((self.num_scales + 1) * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        self.gnn_layers = nn.ModuleList(
            [GNNLayer(hidden_dim, hidden_dim) for _ in range(num_layers)]
        )
        self.output_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, coords: torch.Tensor, laplacian: torch.Tensor,
                weight: torch.Tensor, **kwargs) -> torch.Tensor:
        B, N, _ = coords.shape
        h0 = self.input_proj(coords)

        times = torch.exp(self.log_times)
        multi_h = self.chebyshev.forward_multiscale(laplacian, h0, times)

        scale_list = [h0] + [multi_h[s] for s in range(self.num_scales)]
        h_cat = torch.cat(scale_list, dim=-1)
        h_enriched = self.feature_fusion(h_cat)

        # Normalized adjacency
        degrees = weight.sum(dim=-1)
        deg_inv_sqrt = torch.zeros_like(degrees)
        mask = degrees > 0
        deg_inv_sqrt[mask] = 1.0 / torch.sqrt(degrees[mask])
        D_inv_sqrt = torch.diag_embed(deg_inv_sqrt)
        A_norm = torch.bmm(torch.bmm(D_inv_sqrt, weight), D_inv_sqrt)

        h = h_enriched
        for layer in self.gnn_layers:
            h = layer(h, A_norm) + h

        return self.output_proj(h)


# ══════════════════════════════════════════════════════════
#  HK MODEL 2: Heat Kernel Distance-Weighted GNN
# ══════════════════════════════════════════════════════════

class HeatKernelDistanceGNNLayer(nn.Module):
    """
    GNN layer where message weight = exp(-d_HK(i,j) / τ).
    Heat kernel distance: d_HK(i,j) = || K_t[i,:] - K_t[j,:] ||_2
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.message_net = nn.Linear(hidden_dim, hidden_dim)
        self.update_net = nn.GRUCell(hidden_dim, hidden_dim)
        self.temperature = nn.Parameter(torch.tensor(1.0))
        self.bn = nn.BatchNorm1d(hidden_dim)

    def forward(self, h: torch.Tensor, heat_dist: torch.Tensor) -> torch.Tensor:
        B, N, D = h.shape
        msg_j = self.message_net(h)

        tau = torch.clamp(self.temperature, min=1e-3)
        weights = torch.exp(-heat_dist / tau)

        eye = torch.eye(N, device=h.device).unsqueeze(0)
        weights = weights * (1 - eye)

        agg = torch.bmm(weights, msg_j)
        w_sum = weights.sum(dim=-1, keepdim=True).clamp(min=1e-10)
        agg = agg / w_sum

        h_flat = h.reshape(B * N, D)
        agg_flat = agg.reshape(B * N, D)
        h_new = self.update_net(agg_flat, h_flat)
        h_new = self.bn(h_new).reshape(B, N, D)
        return h_new


class HeatKernelDistanceGNN(nn.Module):
    """
    Standard GNN backbone with messages weighted by heat kernel distance.
    d_HK(i,j) respects intrinsic graph geometry (Coifman & Lafon 2006).
    """

    def __init__(self, in_dim: int = 2, hidden_dim: int = EMBEDDING_DIM,
                 out_dim: int = EMBEDDING_DIM, num_layers: int = NUM_LAYERS,
                 diffusion_times: list | None = None,
                 chebyshev_order: int = CHEBYSHEV_ORDER):
        super().__init__()
        self.name = "HeatKernelDistanceGNN"

        if diffusion_times is None:
            diffusion_times = DIFFUSION_TIMES

        self.log_times = nn.Parameter(
            torch.log(torch.tensor(diffusion_times, dtype=torch.float32))
        )
        self.chebyshev = ChebyshevHeatKernel(K=chebyshev_order)
        self.num_scales = len(diffusion_times)

        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.gnn_layers = nn.ModuleList(
            [HeatKernelDistanceGNNLayer(hidden_dim) for _ in range(num_layers)]
        )
        self.output_proj = nn.Linear(hidden_dim, out_dim)

    def _compute_heat_distance(self, laplacian: torch.Tensor) -> torch.Tensor:
        B, N, _ = laplacian.shape
        device = laplacian.device
        times = torch.exp(self.log_times)
        I_feat = torch.eye(N, device=device).unsqueeze(0).expand(B, -1, -1)

        dist_sum = torch.zeros(B, N, N, device=device)
        for s in range(self.num_scales):
            t_val = times[s].unsqueeze(0)
            K_t = self.chebyshev(laplacian, I_feat, t_val)
            dist_sum += torch.cdist(K_t, K_t, p=2)

        return dist_sum / self.num_scales

    def forward(self, coords: torch.Tensor, laplacian: torch.Tensor,
                weight: torch.Tensor = None, **kwargs) -> torch.Tensor:
        heat_dist = self._compute_heat_distance(laplacian)
        h = self.input_proj(coords)
        for layer in self.gnn_layers:
            h = layer(h, heat_dist) + h
        return self.output_proj(h)


# ══════════════════════════════════════════════════════════
#  HK MODEL 3: Full Model (Features + Distance)
# ══════════════════════════════════════════════════════════

class HeatKernelFull(nn.Module):
    """
    Combines HK Feature Extraction (Model 1) + HK Distance Weighting (Model 2).
    This is the main proposed contribution.
    """

    def __init__(self, in_dim: int = 2, hidden_dim: int = EMBEDDING_DIM,
                 out_dim: int = EMBEDDING_DIM, num_layers: int = NUM_LAYERS,
                 diffusion_times: list | None = None,
                 chebyshev_order: int = CHEBYSHEV_ORDER):
        super().__init__()
        self.name = "HeatKernelFull"

        if diffusion_times is None:
            diffusion_times = DIFFUSION_TIMES
        self.num_scales = len(diffusion_times)

        self.log_times = nn.Parameter(
            torch.log(torch.tensor(diffusion_times, dtype=torch.float32))
        )
        self.chebyshev = ChebyshevHeatKernel(K=chebyshev_order)

        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.feature_fusion = nn.Sequential(
            nn.Linear((self.num_scales + 1) * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.gnn_layers = nn.ModuleList(
            [HeatKernelDistanceGNNLayer(hidden_dim) for _ in range(num_layers)]
        )
        self.output_proj = nn.Linear(hidden_dim, out_dim)

    def _compute_heat_distance(self, laplacian: torch.Tensor) -> torch.Tensor:
        B, N, _ = laplacian.shape
        device = laplacian.device
        times = torch.exp(self.log_times)
        I_feat = torch.eye(N, device=device).unsqueeze(0).expand(B, -1, -1)

        dist_sum = torch.zeros(B, N, N, device=device)
        for s in range(self.num_scales):
            t_val = times[s].unsqueeze(0)
            K_t = self.chebyshev(laplacian, I_feat, t_val)
            dist_sum += torch.cdist(K_t, K_t, p=2)
        return dist_sum / self.num_scales

    def forward(self, coords: torch.Tensor, laplacian: torch.Tensor,
                weight: torch.Tensor = None, **kwargs) -> torch.Tensor:
        B, N, _ = coords.shape
        times = torch.exp(self.log_times)

        h0 = self.input_proj(coords)
        multi_h = self.chebyshev.forward_multiscale(laplacian, h0, times)
        scale_list = [h0] + [multi_h[s] for s in range(self.num_scales)]
        h_cat = torch.cat(scale_list, dim=-1)
        h = self.feature_fusion(h_cat)

        heat_dist = self._compute_heat_distance(laplacian)
        for layer in self.gnn_layers:
            h = layer(h, heat_dist) + h

        return self.output_proj(h)


# ══════════════════════════════════════════════════════════
#  HK MODEL 4: Hierarchical Spectral Clustering
# ══════════════════════════════════════════════════════════

class SpectralClusteringHK(nn.Module):
    """Spectral Clustering using the Heat Kernel eigenvectors."""

    def __init__(self, n_clusters: int = 5):
        super().__init__()
        self.n_clusters = n_clusters

    def forward(self, K_t: torch.Tensor) -> torch.Tensor:
        B, N, _ = K_t.shape
        vals, vecs = torch.linalg.eigh(K_t)
        spectral_emb = vecs[:, :, -self.n_clusters:]
        return self._batch_kmeans(spectral_emb, self.n_clusters)

    def _batch_kmeans(self, x: torch.Tensor, k: int, iters: int = 5):
        B, N, D = x.shape
        indices = torch.randint(0, N, (B, k), device=x.device)
        batch_idx = torch.arange(B, device=x.device).unsqueeze(1)
        centroids = x[batch_idx, indices]

        for _ in range(iters):
            dist = torch.cdist(x, centroids)
            assignments = torch.argmin(dist, dim=-1)
            new_centroids = []
            for i in range(k):
                mask = (assignments == i).float()
                mask_sum = mask.sum(dim=1, keepdim=True) + 1e-10
                c = (x * mask.unsqueeze(-1)).sum(dim=1) / mask_sum
                new_centroids.append(c)
            centroids = torch.stack(new_centroids, dim=1)

        return assignments


class HeatKernelHierarchicalTSP(nn.Module):
    """
    Heat Kernel for Graph Coarsening + Hierarchical solving.
    Uses HK spectral clustering to identify natural geometry clusters,
    then solves via coarse→fine message passing.
    """

    def __init__(self, in_dim: int = 2, hidden_dim: int = EMBEDDING_DIM,
                 out_dim: int = EMBEDDING_DIM, n_clusters: int = 5,
                 chebyshev_order: int = CHEBYSHEV_ORDER, **kwargs):
        super().__init__()
        self.name = "HeatKernelHierarchical"
        self.n_clusters = n_clusters

        self.encoder = nn.Linear(in_dim, hidden_dim)
        self.clustering = SpectralClusteringHK(n_clusters=n_clusters)
        self.chebyshev = ChebyshevHeatKernel(K=chebyshev_order)

        self.coarse_gnn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.local_gnn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.output_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, coords: torch.Tensor, laplacian: torch.Tensor,
                **kwargs) -> torch.Tensor:
        B, N, _ = coords.shape
        h = self.encoder(coords)

        t = torch.tensor(0.5, device=coords.device)
        I = torch.eye(N, device=coords.device).unsqueeze(0).expand(B, -1, -1)
        K_local = self.chebyshev(laplacian, I, t)

        cluster_ids = self.clustering(K_local)

        coarse_feats = []
        for i in range(self.n_clusters):
            mask = (cluster_ids == i).float()
            mask_sum = mask.sum(dim=1, keepdim=True) + 1e-10
            c_feat = (h * mask.unsqueeze(-1)).sum(dim=1) / mask_sum
            coarse_feats.append(c_feat)
        coarse_h = torch.stack(coarse_feats, dim=1)

        coarse_h = self.coarse_gnn(coarse_h)

        h_refined = h.clone()
        for i in range(self.n_clusters):
            mask = (cluster_ids == i).unsqueeze(-1)
            h_refined = torch.where(mask, h + coarse_h[:, i:i+1, :], h_refined)

        h_refined = self.local_gnn(h_refined)
        return self.output_proj(h_refined)


# ══════════════════════════════════════════════════════════
#  FACTORY
# ══════════════════════════════════════════════════════════

MODEL_REGISTRY = {
    "GNN": StandardGNN,
    "GAT": GAT,
    "HeatKernelFeatureGNN": HeatKernelFeatureGNN,
    "HeatKernelDistanceGNN": HeatKernelDistanceGNN,
    "HeatKernelFull": HeatKernelFull,
    "HeatKernelHierarchical": HeatKernelHierarchicalTSP,
}

MODEL_LABELS = {
    "GNN": "GNN Baseline",
    "GAT": "GAT Baseline",
    "HeatKernelFeatureGNN": "GNN + HK Features",
    "HeatKernelDistanceGNN": "GNN + HK Distance",
    "HeatKernelFull": "HK Full (Ours)",
    "HeatKernelHierarchical": "HK Hierarchical",
}

MODEL_COLORS = {
    "GNN": "#e74c3c",
    "GAT": "#3498db",
    "HeatKernelFeatureGNN": "#27ae60",
    "HeatKernelDistanceGNN": "#2980b9",
    "HeatKernelFull": "#8e44ad",
    "HeatKernelHierarchical": "#e67e22",
}

ALL_MODELS = list(MODEL_REGISTRY.keys())


def create_model(model_type: str, device=None, **kwargs) -> nn.Module:
    """Create a model by name and move to device."""
    if device is None:
        device = DEVICE
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_type}. Choose from {ALL_MODELS}")
    return MODEL_REGISTRY[model_type](**kwargs).to(device)


# ──────────────────────────────────────────────────────────
# Self-test
# ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Model smoke test — forward pass on random data")
    print("=" * 60)

    B, N = 2, 20
    coords = torch.randn(B, N, 2, device=DEVICE)
    W = torch.rand(B, N, N, device=DEVICE)
    W = (W + W.transpose(1, 2)) / 2
    W.diagonal(dim1=1, dim2=2).zero_()
    L = torch.eye(N, device=DEVICE).unsqueeze(0).expand(B, -1, -1) - W / (W.sum(-1, keepdim=True) + 1e-10)

    for name in ALL_MODELS:
        model = create_model(name)
        out = model(coords=coords, weight=W, laplacian=L, dist_matrix=W)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  {MODEL_LABELS[name]:<30s}  output={tuple(out.shape)}  "
              f"params={n_params:,}")

    print("\n[OK] All models pass.")
