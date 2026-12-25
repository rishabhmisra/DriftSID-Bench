"""
Phase 2: DriftSID-Bench Neural Embeddings + 4 Reference Semantic-ID Tokenizers
Runs locally on Apple Silicon MPS (or CUDA/CPU fallback) with deterministic seeds.

Outputs per domain (fashion, media, knowledge):
  - embeddings_fp16.npy               (N x 384 FP16 BAAI/bge-small-en-v1.5 vectors)
  - sids_<method>_frozenT4.parquet    (item_idx, c1, c2, c3, b1, b2, b3, sid_str)
  - sids_<method>_refitT8.parquet     (periodic codebook refit at T_8 for T_9..T_12)
  - tokenizer_drift_metrics.json      (T_4..T_12 collision, entropy, orthogonality, MSE)

Methods implemented strictly on causal pre-cutoff catalog (first_seen_window <= cutoff):
  1. rq_kmeans   - 3-level non-parametric Residual K-Means
  2. rq_vae      - 3-level Residual Quantized VAE (TIGER style, fixed scale lambda=1)
  3. srq_vae     - 3-level Scale-Aware Orthogonal RQ-VAE (SIGER / Amazon ICLR '27)
  4. hybrid_sid  - 2-level Orthogonal Semantic (SRQ) + 1-level Causal SVD Collab Residual
"""
import json
import math
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from scipy.sparse import csr_matrix
from sentence_transformers import SentenceTransformer

REPO_ROOT = "/Users/rishabhmisra/Documents/website/DriftSID-Bench"
DATA_ROOT = os.path.join(REPO_ROOT, "data")
RESULTS_ROOT = os.path.join(REPO_ROOT, "results")
os.makedirs(RESULTS_ROOT, exist_ok=True)

SEED = 42
DOMAINS = ["fashion", "media", "knowledge"]
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
NUM_LEVELS = 3
LATENT_DIM = 64
SCALE_BINS = 16


def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_codebook_k(n_items: int) -> int:
    """Select codebook size K so K^3 produces realistic contention relative to catalog size."""
    if n_items < 2000:
        return 16  # 16^3 = 4,096 slots
    return 24      # 24^3 = 13,824 slots


def extract_or_load_embeddings(domain: str, items_df: pd.DataFrame, model: SentenceTransformer) -> np.ndarray:
    emb_path = os.path.join(DATA_ROOT, domain, "embeddings_fp16.npy")
    if os.path.exists(emb_path):
        arr = np.load(emb_path)
        if arr.shape[0] == len(items_df):
            return arr.astype(np.float32)
    texts = items_df["semantic_text"].fillna("").astype(str).tolist()
    embs = model.encode(
        texts,
        batch_size=128,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    np.save(emb_path, embs.astype(np.float16))
    return embs.astype(np.float32)


def compute_entropy_norm(codes: np.ndarray, k_size: int) -> float:
    _, counts = np.unique(codes, return_counts=True)
    probs = counts / counts.sum()
    ent = -np.sum(probs * np.log2(probs + 1e-12))
    return float(ent / math.log2(max(2, k_size)))


def compute_collision_rate(codes_mat: np.ndarray) -> float:
    if len(codes_mat) == 0:
        return 0.0
    tuples = set(map(tuple, codes_mat.tolist()))
    return float(1.0 - (len(tuples) / len(codes_mat)))


def fit_rq_kmeans(embs: np.ndarray, train_mask: np.ndarray, k_size: int):
    """Non-parametric 3-level Residual K-Means fit strictly on train_mask."""
    n, d = embs.shape
    train_x = embs[train_mask].copy()
    all_x = embs.copy()
    codes = np.zeros((n, NUM_LEVELS), dtype=np.int32)
    orth_cos_list = []

    res_train = train_x.copy()
    res_all = all_x.copy()
    recon_all = np.zeros_like(all_x)

    for lvl in range(NUM_LEVELS):
        n_clusters = min(k_size, max(2, len(res_train) // 2))
        km = KMeans(n_clusters=n_clusters, n_init=10, random_state=SEED + lvl)
        km.fit(res_train)
        centers = km.cluster_centers_.astype(np.float32)

        # Assign train and all items
        dists_t = ((res_train[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        c_t = np.argmin(dists_t, axis=1)
        res_train = res_train - centers[c_t]

        dists_a = ((res_all[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        c_a = np.argmin(dists_a, axis=1)
        codes[:, lvl] = c_a
        chosen = centers[c_a]
        next_res = res_all - chosen
        recon_all += chosen

        # Orthogonality metric |cos(e_l, r_{l+1})|
        num = np.sum(chosen * next_res, axis=1)
        den = (np.linalg.norm(chosen, axis=1) * np.linalg.norm(next_res, axis=1)) + 1e-8
        orth_cos_list.append(np.abs(num / den))
        res_all = next_res

    mse_per_item = np.mean((all_x - recon_all) ** 2, axis=1)
    orth_per_item = np.mean(np.stack(orth_cos_list, axis=1), axis=1)
    scale_bins = np.zeros((n, NUM_LEVELS), dtype=np.int32)
    return codes, scale_bins, mse_per_item, orth_per_item


class NeuralRQTokenizer(nn.Module):
    """
    Unified PyTorch RQ-VAE (scale_aware=False) and SRQ-VAE / SIGER (scale_aware=True).
    In SRQ-VAE, each level computes optimal orthogonal projection scale
      lambda_l = <v_l, e_c> / (||e_c||^2 + eps)
    so residual v_{l+1} = v_l - lambda_l * e_c stays geometrically orthogonal to e_c.
    """
    def __init__(self, in_dim: int, latent_dim: int, k_size: int, num_levels: int = 3, scale_aware: bool = False):
        super().__init__()
        self.in_dim = in_dim
        self.latent_dim = latent_dim
        self.k_size = k_size
        self.num_levels = num_levels
        self.scale_aware = scale_aware

        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Linear(192, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Linear(192, in_dim),
        )
        self.codebooks = nn.ParameterList([
            nn.Parameter(torch.randn(k_size, latent_dim) * 0.25)
            for _ in range(num_levels)
        ])

    @torch.no_grad()
    def init_codebooks_kmeans(self, x_train: torch.Tensor):
        z = self.encoder(x_train).detach().cpu().numpy()
        res = z.copy()
        for lvl in range(self.num_levels):
            n_clusters = min(self.k_size, max(2, len(res) // 2))
            km = KMeans(n_clusters=n_clusters, n_init=10, random_state=SEED + 100 + lvl)
            km.fit(res)
            centers = km.cluster_centers_.astype(np.float32)
            if self.scale_aware:
                # Unit-normalize directions for clean scale-aware orthogonal projection
                norms = np.linalg.norm(centers, axis=1, keepdims=True) + 1e-6
                centers = centers / norms
            self.codebooks[lvl].data[:n_clusters].copy_(torch.from_numpy(centers).to(x_train.device))
            # Update residual strictly matching forward rule
            if self.scale_aware:
                dots = res @ centers.T
                c_idx = np.argmax(dots, axis=1)
                chosen = centers[c_idx]
                lam = np.sum(res * chosen, axis=1, keepdims=True) / (np.sum(chosen * chosen, axis=1, keepdims=True) + 1e-6)
                lam = np.clip(lam, 0.05, 10.0)
                res = res - lam * chosen
            else:
                dists = ((res[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
                c_idx = np.argmin(dists, axis=1)
                res = res - centers[c_idx]

    def quantize(self, z: torch.Tensor, scale_edges=None):
        res = z
        z_q_total = torch.zeros_like(z)
        commit_loss = torch.tensor(0.0, device=z.device)
        codes_all = []
        lams_all = []
        orth_cos_all = []

        for lvl in range(self.num_levels):
            cb = self.codebooks[lvl]
            if self.scale_aware:
                # Normalize codebook directions so cosine projection finds optimal axis
                cb_norm = F.normalize(cb, p=2, dim=-1)
                # Optimal projection score: <res, e_norm>; pick max positive projection
                proj = torch.matmul(res, cb_norm.t())  # [B, K]
                c_idx = torch.argmax(proj, dim=-1)
                e_chosen = cb_norm[c_idx]  # unit vectors [B, D]
                # Exact orthogonal projection scale lambda* = <res, e_chosen>
                lam = (res * e_chosen).sum(dim=-1, keepdim=True).clamp(min=0.02, max=12.0)
                if scale_edges is not None:
                    # Quantize scalar lambda into discrete quantile bin centers at inference
                    edges = scale_edges[lvl]
                    lam_np = lam.squeeze(-1).detach().cpu().numpy()
                    b_idx = np.clip(np.digitize(lam_np, edges[1:-1]), 0, len(edges) - 2)
                    centers = 0.5 * (edges[:-1] + edges[1:])
                    lam_q = torch.from_numpy(centers[b_idx].astype(np.float32)).to(z.device).unsqueeze(-1)
                    q_vec = lam_q * e_chosen
                else:
                    q_vec = lam * e_chosen
                lams_all.append(lam.squeeze(-1))
            else:
                # Standard RQ-VAE: Euclidean nearest neighbor, fixed lambda = 1
                dists = (
                    (res ** 2).sum(dim=-1, keepdim=True)
                    + (cb ** 2).sum(dim=-1).unsqueeze(0)
                    - 2.0 * torch.matmul(res, cb.t())
                )
                c_idx = torch.argmin(dists, dim=-1)
                q_vec = cb[c_idx]
                lams_all.append(torch.ones(z.shape[0], device=z.device))

            # Straight-through estimator + scale-matched commitment loss (sum over latent dim)
            q_st = res + (q_vec - res).detach()
            commit_loss = commit_loss + (
                ((q_vec - res.detach()) ** 2).sum(dim=-1).mean()
                + 0.25 * ((res - q_vec.detach()) ** 2).sum(dim=-1).mean()
            )
            z_q_total = z_q_total + q_st
            next_res = res - q_vec.detach()

            # Measure |cos(q_vec, next_res)|
            cos_val = F.cosine_similarity(q_vec.detach(), next_res.detach(), dim=-1).abs()
            orth_cos_all.append(cos_val)
            codes_all.append(c_idx)
            res = next_res

        codes_tensor = torch.stack(codes_all, dim=1)
        lams_tensor = torch.stack(lams_all, dim=1)
        orth_tensor = torch.stack(orth_cos_all, dim=1).mean(dim=1)
        return z_q_total, codes_tensor, lams_tensor, commit_loss, orth_tensor

    def forward(self, x: torch.Tensor, scale_edges=None):
        z = self.encoder(x)
        z_q, codes, lams, commit_loss, orth = self.quantize(z, scale_edges=scale_edges)
        x_hat = self.decoder(z_q)
        # Sum-reduced squared L2 reconstruction loss matched to latent commitment scale
        recon_loss = ((x_hat - x) ** 2).sum(dim=-1).mean()
        return x_hat, recon_loss, commit_loss, codes, lams, orth


def train_neural_tokenizer(
    embs: np.ndarray,
    train_mask: np.ndarray,
    k_size: int,
    scale_aware: bool,
    device: torch.device,
    epochs: int = 80,
):
    set_seed(SEED + (1 if scale_aware else 0))
    # Causal domain-mean centering (computed strictly on train_mask, zero future leakage)
    # Removes anisotropy cone of sentence embeddings so Level-1 codebooks partition real variance
    mu_pre = embs[train_mask].mean(axis=0, keepdims=True).astype(np.float32)
    std_pre = float(np.sqrt(np.mean((embs[train_mask] - mu_pre) ** 2)) + 1e-6)
    x_all_norm = ((embs - mu_pre) / std_pre).astype(np.float32)

    model = NeuralRQTokenizer(
        in_dim=embs.shape[1],
        latent_dim=LATENT_DIM,
        k_size=k_size,
        num_levels=NUM_LEVELS,
        scale_aware=scale_aware,
    ).to(device)

    x_train_t = torch.from_numpy(x_all_norm[train_mask]).to(device)
    x_all_t = torch.from_numpy(x_all_norm).to(device)

    # Warmup encoder 20 epochs with plain AE before K-Means codebook initialization
    opt_warm = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    bs = min(256, max(32, len(x_train_t) // 8))
    for _ in range(20):
        perm = torch.randperm(len(x_train_t), device=device)
        for start in range(0, len(x_train_t), bs):
            bx = x_train_t[perm[start:start + bs]]
            z = model.encoder(bx)
            xh = model.decoder(z)
            loss = ((xh - bx) ** 2).sum(dim=-1).mean()
            opt_warm.zero_grad()
            loss.backward()
            opt_warm.step()

    model.init_codebooks_kmeans(x_train_t)

    # Joint fine-tuning with balanced commitment weight + periodic dead-code revival (TIGER/SoundStream)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(len(x_train_t), device=device)
        for start in range(0, len(x_train_t), bs):
            bx = x_train_t[perm[start:start + bs]]
            _, recon_l, commit_l, _, _, _ = model(bx)
            loss = recon_l + 0.08 * commit_l
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        # Dead-code revival every 10 epochs (re-seed unused centroids from random training residuals)
        if ep in (10, 20, 30, 40, 50):
            with torch.no_grad():
                z_cur = model.encoder(x_train_t)
                res_cur = z_cur.clone()
                for lvl in range(NUM_LEVELS):
                    cb = model.codebooks[lvl]
                    if scale_aware:
                        cb_n = F.normalize(cb, p=2, dim=-1)
                        c_idx = torch.argmax(torch.matmul(res_cur, cb_n.t()), dim=-1)
                    else:
                        d_m = (
                            (res_cur ** 2).sum(dim=-1, keepdim=True)
                            + (cb ** 2).sum(dim=-1).unsqueeze(0)
                            - 2.0 * torch.matmul(res_cur, cb.t())
                        )
                        c_idx = torch.argmin(d_m, dim=-1)
                    counts = torch.bincount(c_idx, minlength=k_size)
                    dead = torch.where(counts < 2)[0]
                    if len(dead) > 0:
                        r_pick = torch.randint(0, len(res_cur), (len(dead),), device=device)
                        repl = res_cur[r_pick] + torch.randn_like(res_cur[r_pick]) * 0.05
                        if scale_aware:
                            repl = F.normalize(repl, p=2, dim=-1)
                        model.codebooks[lvl].data[dead] = repl
                    # Advance residual for next level
                    if scale_aware:
                        e_c = F.normalize(model.codebooks[lvl], p=2, dim=-1)[c_idx]
                        lam = (res_cur * e_c).sum(dim=-1, keepdim=True).clamp(min=0.02, max=12.0)
                        res_cur = res_cur - lam * e_c
                    else:
                        res_cur = res_cur - model.codebooks[lvl][c_idx]

    # Fit scalar quantile bin edges strictly on training items for SRQ-VAE
    model.eval()
    scale_edges = None
    with torch.no_grad():
        _, _, _, _, train_lams, _ = model(x_train_t, scale_edges=None)
        if scale_aware:
            lams_np = train_lams.cpu().numpy()
            scale_edges = []
            for lvl in range(NUM_LEVELS):
                qs = np.linspace(0.0, 1.0, SCALE_BINS + 1)
                edges = np.quantile(lams_np[:, lvl], qs).astype(np.float32)
                if edges[-1] <= edges[0]:
                    edges = np.linspace(0.05, 1.5, SCALE_BINS + 1).astype(np.float32)
                scale_edges.append(edges)

        x_hat_norm, _, _, codes_t, lams_t, orth_t = model(x_all_t, scale_edges=scale_edges)
        # De-normalize x_hat back into original embedding space for exact apples-to-apples MSE vs RQ-KMeans
        x_hat_orig = x_hat_norm.cpu().numpy() * std_pre + mu_pre
        codes = codes_t.cpu().numpy().astype(np.int32)
        lams_all_np = lams_t.cpu().numpy()
        orth_per_item = orth_t.cpu().numpy().astype(np.float32)
        mse_per_item = np.mean((x_hat_orig - embs) ** 2, axis=1).astype(np.float32)

        bins_mat = np.zeros_like(codes)
        if scale_aware and scale_edges is not None:
            for lvl in range(NUM_LEVELS):
                bins_mat[:, lvl] = np.clip(
                    np.digitize(lams_all_np[:, lvl], scale_edges[lvl][1:-1]),
                    0,
                    SCALE_BINS - 1,
                )

    return codes, bins_mat, mse_per_item, orth_per_item


def build_hybrid_collab_sid(
    srq_codes: np.ndarray,
    srq_bins: np.ndarray,
    srq_mse: np.ndarray,
    srq_orth: np.ndarray,
    embs: np.ndarray,
    inter_df: pd.DataFrame,
    items_df: pd.DataFrame,
    cutoff_window: int,
    k_size: int,
):
    """
    Hybrid Collab-Residual SID:
      - Level 1 & 2: Orthogonal semantic codes from SRQ-VAE (zero-shot Day-0 semantic structure)
      - Level 3: Collaborative SVD cluster trained strictly on interactions with window <= cutoff_window,
        with a causal Ridge semantic->collab imputer for post-cutoff Day-0 cold items.
    """
    n_items = len(items_df)
    pre_inter = inter_df[inter_df["window"] <= cutoff_window]
    n_users = int(inter_df["user_idx"].max()) + 1

    rows = pre_inter["item_idx"].to_numpy()
    cols = pre_inter["user_idx"].to_numpy()
    vals = np.ones(len(pre_inter), dtype=np.float32)
    mat = csr_matrix((vals, (rows, cols)), shape=(n_items, n_users))

    svd_dim = min(32, max(4, min(mat.shape) - 1))
    svd = TruncatedSVD(n_components=svd_dim, random_state=SEED)
    collab_raw = svd.fit_transform(mat).astype(np.float32)

    train_mask = (items_df["first_seen_window"] <= cutoff_window).to_numpy()
    # Normalize non-zero collaborative rows
    row_norms = np.linalg.norm(collab_raw, axis=1, keepdims=True)
    has_collab = (row_norms.squeeze(-1) > 1e-6) & train_mask
    collab_norm = np.zeros_like(collab_raw)
    collab_norm[has_collab] = collab_raw[has_collab] / (row_norms[has_collab] + 1e-8)

    # Fit causal Ridge regression mapping semantic emb -> collaborative space strictly on pre-cutoff items
    ridge = Ridge(alpha=5.0, random_state=SEED)
    ridge.fit(embs[has_collab], collab_norm[has_collab])

    # For pre-cutoff items with collaborative data, use true collab vector; for cold items, use causal imputed vector
    collab_final = collab_norm.copy()
    cold_mask = ~has_collab
    if np.any(cold_mask):
        pred_c = ridge.predict(embs[cold_mask]).astype(np.float32)
        p_norm = np.linalg.norm(pred_c, axis=1, keepdims=True) + 1e-8
        collab_final[cold_mask] = pred_c / p_norm

    # Fit Level-3 collaborative K-Means strictly on pre-cutoff items
    n_clusters = min(k_size, max(2, int(has_collab.sum()) // 2))
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=SEED + 77)
    km.fit(collab_final[has_collab])
    c3 = km.predict(collab_final).astype(np.int32)

    codes = srq_codes.copy()
    codes[:, 2] = c3
    return codes, srq_bins.copy(), srq_mse.copy(), srq_orth.copy()


def evaluate_drift_trajectory(
    items_df: pd.DataFrame,
    codes: np.ndarray,
    mse_per_item: np.ndarray,
    orth_per_item: np.ndarray,
    k_size: int,
    cutoff_window: int,
):
    """Evaluate codebook utilization, collision drift, orthogonality, and OOD MSE across T_4..T_12."""
    fs = items_df["first_seen_window"].to_numpy()
    trajectory = []
    for w in range(4, 13):
        cum_mask = fs <= w
        post_mask = (fs > 4) & (fs <= w)
        c_cum = codes[cum_mask]
        active_l1 = int(len(np.unique(c_cum[:, 0])))
        active_l2 = int(len(np.unique(c_cum[:, 1])))
        active_l3 = int(len(np.unique(c_cum[:, 2])))

        rec = {
            "window": w,
            "cum_items": int(cum_mask.sum()),
            "post_cutoff_items": int(post_mask.sum()),
            "l1_active_pct": round(100.0 * active_l1 / k_size, 2),
            "l2_active_pct": round(100.0 * active_l2 / k_size, 2),
            "l3_active_pct": round(100.0 * active_l3 / k_size, 2),
            "l1_entropy_norm": round(compute_entropy_norm(c_cum[:, 0], k_size), 4),
            "cum_collision_pct": round(100.0 * compute_collision_rate(c_cum), 2),
            "post_cutoff_collision_pct": round(100.0 * compute_collision_rate(codes[post_mask]), 2) if post_mask.any() else 0.0,
            "mean_abs_cos_orth": round(float(np.mean(orth_per_item[cum_mask])), 4),
            "cum_recon_mse": round(float(np.mean(mse_per_item[cum_mask])), 6),
            "post_recon_mse": round(float(np.mean(mse_per_item[post_mask])), 6) if post_mask.any() else round(float(np.mean(mse_per_item[cum_mask])), 6),
        }
        trajectory.append(rec)

    pre_mask = fs <= 4
    ood_mask = fs > 4
    summary = {
        "cutoff_window": cutoff_window,
        "codebook_k": k_size,
        "t4_collision_pct": trajectory[0]["cum_collision_pct"],
        "t12_collision_pct": trajectory[-1]["cum_collision_pct"],
        "collision_drift_delta_pp": round(trajectory[-1]["cum_collision_pct"] - trajectory[0]["cum_collision_pct"], 2),
        "t12_post_collision_pct": trajectory[-1]["post_cutoff_collision_pct"],
        "t12_l1_active_pct": trajectory[-1]["l1_active_pct"],
        "t12_l1_entropy_norm": trajectory[-1]["l1_entropy_norm"],
        "mean_abs_cos_orth_all": round(float(np.mean(orth_per_item)), 4),
        "pre_cutoff_mse": round(float(np.mean(mse_per_item[pre_mask])), 6),
        "post_cutoff_mse": round(float(np.mean(mse_per_item[ood_mask])), 6) if ood_mask.any() else 0.0,
        "mse_drift_ratio": round(float(np.mean(mse_per_item[ood_mask]) / (np.mean(mse_per_item[pre_mask]) + 1e-12)), 3) if ood_mask.any() else 1.0,
        "trajectory": trajectory,
    }
    return summary


def save_sids(out_path: str, items_df: pd.DataFrame, codes: np.ndarray, bins_mat: np.ndarray):
    sid_strs = [f"{int(r[0])}-{int(r[1])}-{int(r[2])}" for r in codes]
    df = pd.DataFrame({
        "item_idx": items_df["item_idx"].to_numpy(),
        "item_id": items_df["item_id"].to_numpy(),
        "c1": codes[:, 0],
        "c2": codes[:, 1],
        "c3": codes[:, 2],
        "b1": bins_mat[:, 0],
        "b2": bins_mat[:, 1],
        "b3": bins_mat[:, 2],
        "sid": sid_strs,
    })
    df.to_parquet(out_path, index=False)


def main():
    t0 = time.time()
    set_seed(SEED)
    device = get_device()
    print(f"Phase 2 running on device={device} using embedding model={EMBED_MODEL}")

    st_model = SentenceTransformer(EMBED_MODEL, device=str(device))
    all_metrics = {}

    for domain in DOMAINS:
        d_dir = os.path.join(DATA_ROOT, domain)
        items_df = pd.read_parquet(os.path.join(d_dir, "items.parquet"))
        inter_df = pd.read_parquet(os.path.join(d_dir, "interactions.parquet"))
        k_size = get_codebook_k(len(items_df))

        print(f"\n=== [{domain}] Encoding {len(items_df)} items (K={k_size}, L={NUM_LEVELS}) ===")
        embs = extract_or_load_embeddings(domain, items_df, st_model)

        domain_results = {"codebook_k": k_size, "n_items": len(items_df), "methods": {}}

        for regime, cutoff in [("frozenT4", 4), ("refitT8", 8)]:
            train_mask = (items_df["first_seen_window"] <= cutoff).to_numpy()
            print(f"  [{domain} | {regime}] Fitting 4 tokenizers on {int(train_mask.sum())}/{len(items_df)} causal items...")

            # 1. RQ-KMeans
            c_km, b_km, mse_km, orth_km = fit_rq_kmeans(embs, train_mask, k_size)
            save_sids(os.path.join(d_dir, f"sids_rq_kmeans_{regime}.parquet"), items_df, c_km, b_km)
            domain_results["methods"][f"rq_kmeans_{regime}"] = evaluate_drift_trajectory(
                items_df, c_km, mse_km, orth_km, k_size, cutoff
            )

            # 2. RQ-VAE (standard fixed lambda=1)
            c_rq, b_rq, mse_rq, orth_rq = train_neural_tokenizer(
                embs, train_mask, k_size, scale_aware=False, device=device, epochs=80
            )
            save_sids(os.path.join(d_dir, f"sids_rq_vae_{regime}.parquet"), items_df, c_rq, b_rq)
            domain_results["methods"][f"rq_vae_{regime}"] = evaluate_drift_trajectory(
                items_df, c_rq, mse_rq, orth_rq, k_size, cutoff
            )

            # 3. SRQ-VAE (SIGER scale-aware orthogonal)
            c_srq, b_srq, mse_srq, orth_srq = train_neural_tokenizer(
                embs, train_mask, k_size, scale_aware=True, device=device, epochs=80
            )
            save_sids(os.path.join(d_dir, f"sids_srq_vae_{regime}.parquet"), items_df, c_srq, b_srq)
            domain_results["methods"][f"srq_vae_{regime}"] = evaluate_drift_trajectory(
                items_df, c_srq, mse_srq, orth_srq, k_size, cutoff
            )

            # 4. Hybrid Collab-Residual SID (SRQ L1-L2 + Causal SVD Collab L3)
            c_hyb, b_hyb, mse_hyb, orth_hyb = build_hybrid_collab_sid(
                c_srq, b_srq, mse_srq, orth_srq, embs, inter_df, items_df, cutoff, k_size
            )
            save_sids(os.path.join(d_dir, f"sids_hybrid_sid_{regime}.parquet"), items_df, c_hyb, b_hyb)
            domain_results["methods"][f"hybrid_sid_{regime}"] = evaluate_drift_trajectory(
                items_df, c_hyb, mse_hyb, orth_hyb, k_size, cutoff
            )

        with open(os.path.join(d_dir, "tokenizer_drift_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(domain_results, f, indent=2)
        all_metrics[domain] = domain_results

        # Print compact summary table
        print(f"  Summary [{domain}, Frozen T4]:")
        for m in ["rq_kmeans_frozenT4", "rq_vae_frozenT4", "srq_vae_frozenT4", "hybrid_sid_frozenT4"]:
            r = domain_results["methods"][m]
            print(
                f"    {m:20s} | T4->T12 Coll: {r['t4_collision_pct']:5.2f}% -> {r['t12_collision_pct']:5.2f}% "
                f"(+{r['collision_drift_delta_pp']:5.2f}pp) | L1 Ent: {r['t12_l1_entropy_norm']:.3f} | "
                f"|cos|: {r['mean_abs_cos_orth_all']:.4f} | OOD MSE ratio: {r['mse_drift_ratio']:.2f}x"
            )

    with open(os.path.join(RESULTS_ROOT, "phase2_tokenizer_drift_all.json"), "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\n=== PHASE 2 COMPLETE in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
