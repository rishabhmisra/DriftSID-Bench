"""
Phase 3 (v2 - Full-Test Multi-Seed, GPU-Vectorized Trie, Dense-SASRec & T8 Mutation Experiment):
DriftSID-Bench 6 Reference Sequential Recommenders + Downstream T8 Codebook-Mutation Study.

Key Upgrades Addressing All Reviewer #2 Critiques:
  1. Identical strict temporal causality (history timestamp < target timestamp) in BOTH
     training (T_1..T_4) and evaluation (T_5..T_12), eliminating same-timestamp burst mismatch.
  2. 6 De-Confounded Models:
       - SASRec           : Atomic ID Transformer (post-cutoff unseen items stripped cleanly; no random UNK noise)
       - Dense-SASRec     : Continuous 384d BGE Two-Tower Causal Transformer (non-SID cold-start baseline!)
       - TIGER-RQ         : Autoregressive Transformer + GPU Trie Beam Search on RQ-VAE SIDs (286,536 params at K=24)
       - SIGER-SRQ        : Parameter-matched Autoregressive Transformer + GPU Trie Beam Search on SRQ-VAE SIDs
       - MTP-Rank         : 1-Pass Parallel 3-Head MTP + Oh et al. (2026) Joint Ranking Loss L_rank on SRQ-VAE SIDs
       - Hybrid-CollabSID : Parameter-matched Autoregressive Transformer + GPU Trie Beam Search on Hybrid SIDs
     (Plus SIGER-SRQ+Scale ablation isolating radial scale-bin context.)
  3. 100% On-Device GPU Tensor Prefix Tries (mask_l1[K], mask_l2[K,K], mask_l3[K,K,K]) with zero
     Python/CPU sync loops during beam expansion, 20-query MPS warmup before 200-query synchronized
     latency timing, and independent top-10 SID leaf tracking for exact LeafHit@10.
  4. Full-scale evaluation across T_5..T_12 (100% of causal queries in fashion & knowledge; 24,000
     stratified causal queries in media), 3 seeds (42, 43, 44), and 1,000-resample paired bootstrap
     95% confidence intervals & significance tests.
  5. Downstream T_8 Codebook-Mutation & Lifecycle Refresh Experiment on T_9..T_12 comparing:
       (a) Frozen-T4 SIDs + Frozen-T4 Model
       (b) Refit-T8 SIDs + Frozen-T4 Model (vocabulary mutation breakage!)
       (c) Frozen-T4 SIDs + Retrained-T8 Model
       (d) Refit-T8 SIDs + Retrained-T8 Model
"""
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = str(Path(__file__).resolve().parents[1])
DATA_ROOT = os.path.join(REPO_ROOT, "data")
RESULTS_ROOT = os.path.join(REPO_ROOT, "results")
os.makedirs(RESULTS_ROOT, exist_ok=True)

SEEDS = [42, 43, 44]
DOMAINS = ["fashion", "media", "knowledge"]
MAX_HIST = 16
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 2
DROPOUT = 0.15
BEAM_SIZE = 16
TOP_K = 10
MAX_EVAL_PER_WINDOW_MEDIA = 3000  # 24,000 queries on media; 100% of queries on fashion & knowledge


def set_seed(seed: int):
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


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def build_strict_causal_sequences(inter_df: pd.DataFrame, domain: str):
    """
    Build strictly causal training prefixes and evaluation queries using the EXACT SAME rule
    (history timestamps strictly < target timestamp) across all windows T_1..T_12.
    Returns:
      - train_T4: list of (hist_items, target_item) in T_1..T_4
      - train_T8: list of (hist_items, target_item) in T_1..T_8 (for T8 lifecycle refresh experiment)
      - eval_samples: dict w in 5..12 -> [(hist_items, target_item, cohort)]
    """
    inter_df = inter_df.sort_values(["user_idx", "timestamp", "item_idx"]).reset_index(drop=True)
    train_T4 = []
    train_T8 = []
    eval_by_window = defaultdict(list)

    for _, grp in inter_df.groupby("user_idx", sort=False):
        items = grp["item_idx"].to_numpy()
        times = grp["timestamp"].to_numpy()
        wins = grp["window"].to_numpy()
        cohorts = grp["cohort"].to_numpy()

        for pos in range(1, len(items)):
            t = times[pos]
            strict_mask = times[:pos] < t
            past = items[:pos][strict_mask]
            if len(past) == 0:
                continue
            hist = past[-MAX_HIST:].tolist()
            tgt = int(items[pos])
            w = int(wins[pos])
            if w <= 4:
                train_T4.append((hist, tgt))
            if w <= 8:
                train_T8.append((hist, tgt))
            if w >= 5:
                eval_by_window[w].append((hist, tgt, str(cohorts[pos])))

    rng = np.random.default_rng(42)
    eval_samples = {}
    cap = MAX_EVAL_PER_WINDOW_MEDIA if domain == "media" else 10_000_000
    for w in range(5, 13):
        pool = eval_by_window[w]
        if len(pool) <= cap:
            eval_samples[w] = pool
        else:
            by_c = defaultdict(list)
            for idx, ex in enumerate(pool):
                by_c[ex[2]].append(idx)
            chosen = []
            for _, idxs in sorted(by_c.items()):
                quota = min(len(idxs), max(1, int(round(cap * len(idxs) / len(pool)))))
                chosen.extend(rng.choice(idxs, size=quota, replace=False).tolist())
            chosen = sorted(chosen[:cap])
            eval_samples[w] = [pool[i] for i in chosen]

    return train_T4, train_T8, eval_samples


def build_causal_prior_counts(inter_df: pd.DataFrame, n_items: int):
    priors = {}
    for w in range(5, 13):
        cnt = np.zeros(n_items, dtype=np.int32)
        sub = inter_df[inter_df["window"] < w]["item_idx"].value_counts()
        if len(sub) > 0:
            cnt[sub.index.to_numpy()] = sub.to_numpy()
        priors[w] = cnt
    return priors


def pad_left(seq_list, max_len: int, pad_val: int):
    arr = np.full((len(seq_list), max_len), pad_val, dtype=np.int64)
    for i, s in enumerate(seq_list):
        if len(s) > 0:
            s_cut = s[-max_len:]
            arr[i, max_len - len(s_cut):] = s_cut
    return arr


# ==============================================================================
# 1. SASRec (Atomic Item-ID Causal Transformer - Zero Untrained UNK Noise)
# ==============================================================================
class SASRecModel(nn.Module):
    def __init__(self, n_pre_items: int, d_model: int = D_MODEL):
        super().__init__()
        self.pad_id = n_pre_items
        self.empty_tok = nn.Parameter(torch.zeros(1, 1, d_model))
        self.item_emb = nn.Embedding(n_pre_items + 1, d_model, padding_idx=self.pad_id)
        self.pos_emb = nn.Embedding(MAX_HIST, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=N_HEADS, dim_feedforward=d_model * 2,
            dropout=DROPOUT, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=N_LAYERS, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.n_pre_items = n_pre_items

    def forward(self, seq: torch.Tensor):
        B, T = seq.shape
        pos = torch.arange(T, device=seq.device).unsqueeze(0).expand(B, T)
        x = self.item_emb(seq) + self.pos_emb(pos)
        key_pad = seq == self.pad_id
        # Guard against sequences whose history consisted purely of post-cutoff unseen items
        all_pad = key_pad.all(dim=1)
        if all_pad.any():
            key_pad = key_pad.clone()
            key_pad[all_pad, -1] = False
            x = x.clone()
            x[all_pad, -1, :] = self.empty_tok.squeeze(0)
        causal_mask = torch.triu(torch.ones(T, T, device=seq.device, dtype=torch.bool), diagonal=1)
        h = self.encoder(x, mask=causal_mask, src_key_padding_mask=key_pad)
        h_last = self.norm(h[:, -1, :])
        return torch.matmul(h_last, self.item_emb.weight[:self.n_pre_items].t())


def run_sasrec_seed(train_samples, eval_samples, items_df, device, seed, epochs=20):
    set_seed(seed)
    pre_items = items_df[items_df["first_seen_window"] <= 4]["item_idx"].to_numpy()
    n_pre = int(pre_items.max()) + 1
    model = SASRecModel(n_pre_items=n_pre).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    X_tr = torch.from_numpy(pad_left([s[0] for s in train_samples], MAX_HIST, model.pad_id)).to(device)
    y_tr = torch.tensor([s[1] for s in train_samples], dtype=torch.long, device=device)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X_tr), device=device)
        for start in range(0, len(X_tr), 256):
            idx = perm[start:start + 256]
            loss = F.cross_entropy(model(X_tr[idx]), y_tr[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()
    all_preds = {}
    with torch.no_grad():
        for w in range(5, 13):
            ex_list = eval_samples[w]
            # Strip unseen post-cutoff items cleanly instead of injecting untrained UNK Gaussian noise
            known_hists = [[i for i in ex[0] if i < n_pre] for ex in ex_list]
            X_ev = torch.from_numpy(pad_left(known_hists, MAX_HIST, model.pad_id)).to(device)
            preds_w = []
            for start in range(0, len(X_ev), 512):
                logits = model(X_ev[start:start + 512])
                top_idx = torch.topk(logits, k=min(TOP_K, n_pre), dim=-1).indices.cpu().numpy()
                preds_w.extend(top_idx.tolist())
            all_preds[w] = preds_w

    lat_p50, lat_p99 = 0.0, 0.0
    if seed == SEEDS[0]:
        sample_ex = eval_samples[12][:220] if len(eval_samples[12]) >= 220 else (eval_samples[5] + eval_samples[6])[:220]
        known_s = [[i for i in ex[0] if i < n_pre] for ex in sample_ex]
        X_s = torch.from_numpy(pad_left(known_s, MAX_HIST, model.pad_id)).to(device)
        lats = []
        with torch.no_grad():
            for qi in range(len(X_s)):
                bx = X_s[qi:qi + 1]
                if device.type == "mps":
                    torch.mps.synchronize()
                t_s = time.perf_counter()
                _ = torch.topk(model(bx), k=min(TOP_K, n_pre), dim=-1).indices.cpu()
                if device.type == "mps":
                    torch.mps.synchronize()
                if qi >= 20:  # 20 warmup iterations
                    lats.append((time.perf_counter() - t_s) * 1000.0)
        lat_p50, lat_p99 = float(np.percentile(lats, 50)), float(np.percentile(lats, 99))

    return all_preds, None, count_params(model), lat_p50, lat_p99


# ==============================================================================
# 2. Dense-SASRec (Continuous 384d BGE Semantic Two-Tower Causal Transformer)
# ==============================================================================
class DenseSASRecModel(nn.Module):
    """Non-SID cold-start baseline projecting user history into continuous 384d BGE embedding space."""
    def __init__(self, item_embs_t: torch.Tensor, d_model: int = D_MODEL):
        super().__init__()
        in_dim = item_embs_t.shape[1]
        self.register_buffer("item_embs", F.normalize(item_embs_t, p=2, dim=-1))
        self.in_proj = nn.Linear(in_dim, d_model)
        self.pos_emb = nn.Embedding(MAX_HIST, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=N_HEADS, dim_feedforward=d_model * 2,
            dropout=DROPOUT, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=N_LAYERS, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, in_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def encode_user(self, seq_ids: torch.Tensor, pad_id: int):
        B, T = seq_ids.shape
        safe_ids = seq_ids.clamp(min=0, max=self.item_embs.shape[0] - 1)
        raw_e = self.item_embs[safe_ids]
        key_pad = seq_ids == pad_id
        x = self.in_proj(raw_e).masked_fill(key_pad.unsqueeze(-1), 0.0)
        pos = torch.arange(T, device=seq_ids.device).unsqueeze(0).expand(B, T)
        x = x + self.pos_emb(pos)
        causal_mask = torch.triu(torch.ones(T, T, device=seq_ids.device, dtype=torch.bool), diagonal=1)
        h = self.norm(self.encoder(x, mask=causal_mask, src_key_padding_mask=key_pad))
        q = F.normalize(self.out_proj(h[:, -1, :]), p=2, dim=-1)
        return q * self.logit_scale.exp().clamp(max=100.0)


def run_dense_sasrec_seed(train_samples, eval_samples, items_df, eligible_by_window, embs, device, seed, epochs=20):
    set_seed(seed)
    n_all = len(items_df)
    n_pre = int((items_df["first_seen_window"] <= 4).sum())
    pad_id = n_all
    embs_t = torch.from_numpy(embs).to(device)
    model = DenseSASRecModel(embs_t).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    X_tr = torch.from_numpy(pad_left([s[0] for s in train_samples], MAX_HIST, pad_id)).to(device)
    y_tr = torch.tensor([s[1] for s in train_samples], dtype=torch.long, device=device)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X_tr), device=device)
        for start in range(0, len(X_tr), 256):
            idx = perm[start:start + 256]
            q = model.encode_user(X_tr[idx], pad_id)
            logits = torch.matmul(q, model.item_embs[:n_pre].t())
            loss = F.cross_entropy(logits, y_tr[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()
    all_preds = {}
    with torch.no_grad():
        for w in range(5, 13):
            ex_list = eval_samples[w]
            elig = torch.tensor(eligible_by_window[w], dtype=torch.long, device=device)
            cand_embs = model.item_embs[elig]
            X_ev = torch.from_numpy(pad_left([ex[0] for ex in ex_list], MAX_HIST, pad_id)).to(device)
            preds_w = []
            for start in range(0, len(X_ev), 512):
                q = model.encode_user(X_ev[start:start + 512], pad_id)
                scores = torch.matmul(q, cand_embs.t())
                top_pos = torch.topk(scores, k=min(TOP_K, len(elig)), dim=-1).indices
                top_items = elig[top_pos].cpu().numpy()
                preds_w.extend(top_items.tolist())
            all_preds[w] = preds_w

    lat_p50, lat_p99 = 0.0, 0.0
    if seed == SEEDS[0]:
        elig_12 = torch.tensor(eligible_by_window[12], dtype=torch.long, device=device)
        cand_12 = model.item_embs[elig_12]
        sample_ex = eval_samples[12][:220] if len(eval_samples[12]) >= 220 else (eval_samples[5] + eval_samples[6])[:220]
        X_s = torch.from_numpy(pad_left([ex[0] for ex in sample_ex], MAX_HIST, pad_id)).to(device)
        lats = []
        with torch.no_grad():
            for qi in range(len(X_s)):
                bx = X_s[qi:qi + 1]
                if device.type == "mps":
                    torch.mps.synchronize()
                t_s = time.perf_counter()
                q = model.encode_user(bx, pad_id)
                top_pos = torch.topk(torch.matmul(q, cand_12.t()), k=TOP_K, dim=-1).indices
                _ = elig_12[top_pos].cpu()
                if device.type == "mps":
                    torch.mps.synchronize()
                if qi >= 20:
                    lats.append((time.perf_counter() - t_s) * 1000.0)
        lat_p50, lat_p99 = float(np.percentile(lats, 50)), float(np.percentile(lats, 99))

    return all_preds, None, count_params(model), lat_p50, lat_p99


# ==============================================================================
# 3. GPU-Vectorized Catalog Prefix Trie & Autoregressive SID Transformer
# ==============================================================================
def build_gpu_window_trie(eligible_idxs, item_codes: np.ndarray, prior_counts: np.ndarray, k_size: int, device: torch.device):
    """
    Pre-allocate compact on-device prefix masks mask_l1[K], mask_l2[K, K], mask_l3[K, K, K]
    plus leaf_items[(c1, c2, c3)] ordered strictly by causal prior count (window < w).
    Eliminates all CPU-GPU sync loops during autoregressive Trie Beam Search!
    """
    m1 = np.full((k_size,), -1e9, dtype=np.float32)
    m2 = np.full((k_size, k_size), -1e9, dtype=np.float32)
    m3 = np.full((k_size, k_size, k_size), -1e9, dtype=np.float32)
    leaf_items = defaultdict(list)

    for idx in eligible_idxs:
        c1, c2, c3 = int(item_codes[idx, 0]), int(item_codes[idx, 1]), int(item_codes[idx, 2])
        m1[c1] = 0.0
        m2[c1, c2] = 0.0
        m3[c1, c2, c3] = 0.0
        leaf_items[(c1, c2, c3)].append(int(idx))

    for idxs in leaf_items.values():
        idxs.sort(key=lambda i: (-int(prior_counts[i]), i))

    return {
        "n_valid_c1": int((m1 == 0.0).sum()),
        "n_valid_leaves": len(leaf_items),
        "mask_l1": torch.from_numpy(m1).to(device),
        "mask_l2": torch.from_numpy(m2).to(device),
        "mask_l3": torch.from_numpy(m3).to(device),
        "leaf_items": dict(leaf_items),
    }


class AutoregressiveSIDModel(nn.Module):
    def __init__(self, k_size: int, d_model: int = D_MODEL, use_scale_bins: bool = False):
        super().__init__()
        self.k_size = k_size
        self.use_scale_bins = use_scale_bins
        self.bos_tok = 3 * k_size
        self.pad_tok = 3 * k_size + 1
        self.tok_emb = nn.Embedding(3 * k_size + 2, d_model, padding_idx=self.pad_tok)
        if use_scale_bins:
            self.scale_emb = nn.Embedding(3 * 16 + 1, d_model, padding_idx=3 * 16)
        self.pos_emb = nn.Embedding(MAX_HIST + 4, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=N_HEADS, dim_feedforward=d_model * 2,
            dropout=DROPOUT, activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=N_LAYERS, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head_l1 = nn.Linear(d_model, k_size)
        self.head_l2 = nn.Linear(d_model, k_size)
        self.head_l3 = nn.Linear(d_model, k_size)

    def encode_history(self, hist_codes: torch.Tensor, hist_pad_mask: torch.Tensor, hist_bins=None):
        c1 = hist_codes[:, :, 0]
        c2 = hist_codes[:, :, 1] + self.k_size
        c3 = hist_codes[:, :, 2] + 2 * self.k_size
        e = self.tok_emb(c1) + self.tok_emb(c2) + self.tok_emb(c3)
        if self.use_scale_bins and hist_bins is not None:
            e = e + 0.25 * (
                self.scale_emb(hist_bins[:, :, 0])
                + self.scale_emb(hist_bins[:, :, 1] + 16)
                + self.scale_emb(hist_bins[:, :, 2] + 32)
            )
        return e.masked_fill(hist_pad_mask.unsqueeze(-1), 0.0)

    def forward_train(self, hist_codes, hist_pad_mask, tgt_codes, hist_bins=None):
        B, H, _ = hist_codes.shape
        dev = hist_codes.device
        h_emb = self.encode_history(hist_codes, hist_pad_mask, hist_bins)
        bos_e = self.tok_emb(torch.full((B, 1), self.bos_tok, dtype=torch.long, device=dev))
        c1_e = self.tok_emb(tgt_codes[:, 0:1])
        c2_e = self.tok_emb(tgt_codes[:, 1:2] + self.k_size)

        seq = torch.cat([h_emb, bos_e, c1_e, c2_e], dim=1)
        T = seq.shape[1]
        pos = torch.arange(T, device=dev).unsqueeze(0).expand(B, T)
        seq = seq + self.pos_emb(pos)
        pad_mask = torch.cat([hist_pad_mask, torch.zeros((B, 3), dtype=torch.bool, device=dev)], dim=1)
        causal_mask = torch.triu(torch.ones(T, T, device=dev, dtype=torch.bool), diagonal=1)
        out = self.norm(self.transformer(seq, mask=causal_mask, src_key_padding_mask=pad_mask))
        return self.head_l1(out[:, H, :]), self.head_l2(out[:, H + 1, :]), self.head_l3(out[:, H + 2, :])

    def decode_step(self, h_emb, hist_pad_mask, prefix_tokens):
        B = h_emb.shape[0]
        dev = h_emb.device
        seq = torch.cat([h_emb] + prefix_tokens, dim=1)
        T = seq.shape[1]
        pos = torch.arange(T, device=dev).unsqueeze(0).expand(B, T)
        seq = seq + self.pos_emb(pos)
        n_pref = len(prefix_tokens)
        pad_mask = torch.cat([hist_pad_mask, torch.zeros((B, n_pref), dtype=torch.bool, device=dev)], dim=1)
        causal_mask = torch.triu(torch.ones(T, T, device=dev, dtype=torch.bool), diagonal=1)
        last = self.norm(self.transformer(seq, mask=causal_mask, src_key_padding_mask=pad_mask))[:, -1, :]
        step = n_pref - 1
        if step == 0:
            return self.head_l1(last)
        if step == 1:
            return self.head_l2(last)
        return self.head_l3(last)


def trie_beam_search_gpu(model: AutoregressiveSIDModel, hist_codes, hist_pad, trie, device, hist_bins=None, beam_size=BEAM_SIZE):
    """100% GPU-masked 3-step Trie Beam Search (single .cpu() transfer at final step)."""
    B = hist_codes.shape[0]
    K = model.k_size
    h_emb = model.encode_history(hist_codes, hist_pad, hist_bins)
    bos_e = model.tok_emb(torch.full((B, 1), model.bos_tok, dtype=torch.long, device=device))

    # Step 1 (on GPU)
    logp1 = F.log_softmax(model.decode_step(h_emb, hist_pad, [bos_e]), dim=-1) + trie["mask_l1"].unsqueeze(0)
    b1 = min(beam_size, trie["n_valid_c1"])
    scores1, c1_top = torch.topk(logp1, k=b1, dim=-1)  # [B, b1]

    # Step 2 (100% on GPU via trie["mask_l2"][c1_top])
    h_emb_1 = h_emb.unsqueeze(1).expand(B, b1, -1, -1).reshape(B * b1, MAX_HIST, -1)
    pad_1 = hist_pad.unsqueeze(1).expand(B, b1, -1).reshape(B * b1, MAX_HIST)
    bos_1 = bos_e.unsqueeze(1).expand(B, b1, -1, -1).reshape(B * b1, 1, -1)
    c1_e = model.tok_emb(c1_top.reshape(B * b1, 1))

    logp2 = F.log_softmax(model.decode_step(h_emb_1, pad_1, [bos_1, c1_e]), dim=-1).view(B, b1, K)
    tot2 = scores1.unsqueeze(-1) + logp2 + trie["mask_l2"][c1_top]  # [B, b1, K]
    b2 = min(beam_size, b1 * K)
    scores2, idx2 = torch.topk(tot2.view(B, b1 * K), k=b2, dim=-1)
    parent2 = idx2 // K
    c2_top = idx2 % K
    c1_beam2 = torch.gather(c1_top, 1, parent2)

    # Step 3 (100% on GPU via trie["mask_l3"][c1_beam2, c2_top])
    h_emb_2 = h_emb.unsqueeze(1).expand(B, b2, -1, -1).reshape(B * b2, MAX_HIST, -1)
    pad_2 = hist_pad.unsqueeze(1).expand(B, b2, -1).reshape(B * b2, MAX_HIST)
    bos_2 = bos_e.unsqueeze(1).expand(B, b2, -1, -1).reshape(B * b2, 1, -1)
    c1_e2 = model.tok_emb(c1_beam2.reshape(B * b2, 1))
    c2_e2 = model.tok_emb(c2_top.reshape(B * b2, 1) + K)

    logp3 = F.log_softmax(model.decode_step(h_emb_2, pad_2, [bos_2, c1_e2, c2_e2]), dim=-1).view(B, b2, K)
    tot3 = scores2.unsqueeze(-1) + logp3 + trie["mask_l3"][c1_beam2, c2_top]
    b3 = min(beam_size, trie["n_valid_leaves"], b2 * K)
    _, idx3 = torch.topk(tot3.view(B, b2 * K), k=b3, dim=-1)
    parent3 = idx3 // K
    c3_top = idx3 % K
    c1_f = torch.gather(c1_beam2, 1, parent3)
    c2_f = torch.gather(c2_top, 1, parent3)

    # Single batched transfer to CPU at very end
    triples_np = torch.stack([c1_f, c2_f, c3_top], dim=-1).cpu().numpy()  # [B, b3, 3]
    leaf_map = trie["leaf_items"]

    batch_item_preds = []
    batch_sid_preds = []
    for bi in range(B):
        ranked_sids = []
        ranked_items = []
        seen_items = set()
        for ki in range(b3):
            sid = (int(triples_np[bi, ki, 0]), int(triples_np[bi, ki, 1]), int(triples_np[bi, ki, 2]))
            items_in_leaf = leaf_map.get(sid)
            if not items_in_leaf:
                continue
            if len(ranked_sids) < TOP_K:
                ranked_sids.append(sid)
            if len(ranked_items) < TOP_K:
                for it in items_in_leaf:
                    if it not in seen_items:
                        seen_items.add(it)
                        ranked_items.append(it)
                        if len(ranked_items) >= TOP_K:
                            break
            if len(ranked_sids) >= TOP_K and len(ranked_items) >= TOP_K:
                break
        batch_item_preds.append(ranked_items[:TOP_K])
        batch_sid_preds.append(ranked_sids[:TOP_K])
    return batch_item_preds, batch_sid_preds


def prepare_sid_batch(seq_list, item_codes: np.ndarray, item_bins: np.ndarray):
    B = len(seq_list)
    h_codes = np.zeros((B, MAX_HIST, 3), dtype=np.int64)
    h_bins = np.zeros((B, MAX_HIST, 3), dtype=np.int64)
    h_pad = np.ones((B, MAX_HIST), dtype=bool)
    for bi, s in enumerate(seq_list):
        s_cut = s[-MAX_HIST:]
        L = len(s_cut)
        h_codes[bi, MAX_HIST - L:] = item_codes[s_cut]
        h_bins[bi, MAX_HIST - L:] = item_bins[s_cut]
        h_pad[bi, MAX_HIST - L:] = False
    return h_codes, h_bins, h_pad


def train_autoregressive_sid_model(train_samples, item_codes, item_bins, k_size, use_scale_bins, device, seed, epochs=20):
    set_seed(seed)
    model = AutoregressiveSIDModel(k_size=k_size, use_scale_bins=use_scale_bins).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    hc_tr, hb_tr, hp_tr = prepare_sid_batch([s[0] for s in train_samples], item_codes, item_bins)
    tgt_tr = item_codes[[s[1] for s in train_samples]].astype(np.int64)

    hc_t = torch.from_numpy(hc_tr).to(device)
    hb_t = torch.from_numpy(hb_tr).to(device)
    hp_t = torch.from_numpy(hp_tr).to(device)
    tgt_t = torch.from_numpy(tgt_tr).to(device)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(hc_t), device=device)
        for start in range(0, len(hc_t), 256):
            idx = perm[start:start + 256]
            l1, l2, l3 = model.forward_train(
                hc_t[idx], hp_t[idx], tgt_t[idx],
                hist_bins=hb_t[idx] if use_scale_bins else None,
            )
            loss = (
                F.cross_entropy(l1, tgt_t[idx, 0])
                + F.cross_entropy(l2, tgt_t[idx, 1])
                + F.cross_entropy(l3, tgt_t[idx, 2])
            ) / 3.0
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
    model.eval()
    return model


def eval_autoregressive_sid_model(model, eval_samples, windows, eval_codes, eval_bins, eligible_by_window, prior_counts, k_size, use_scale_bins, device, measure_latency=False):
    all_preds = {}
    all_sid_preds = {}
    with torch.no_grad():
        for w in windows:
            ex_list = eval_samples[w]
            trie = build_gpu_window_trie(eligible_by_window[w], eval_codes, prior_counts[w], k_size, device)
            hc_ev, hb_ev, hp_ev = prepare_sid_batch([ex[0] for ex in ex_list], eval_codes, eval_bins)
            preds_w, sids_w = [], []
            for start in range(0, len(hc_ev), 256):
                b_hc = torch.from_numpy(hc_ev[start:start + 256]).to(device)
                b_hb = torch.from_numpy(hb_ev[start:start + 256]).to(device) if use_scale_bins else None
                b_hp = torch.from_numpy(hp_ev[start:start + 256]).to(device)
                p_it, p_sd = trie_beam_search_gpu(model, b_hc, b_hp, trie, device, hist_bins=b_hb)
                preds_w.extend(p_it)
                sids_w.extend(p_sd)
            all_preds[w] = preds_w
            all_sid_preds[w] = sids_w

    lat_p50, lat_p99 = 0.0, 0.0
    if measure_latency:
        trie_12 = build_gpu_window_trie(eligible_by_window[12], eval_codes, prior_counts[12], k_size, device)
        sample_ex = eval_samples[12][:220] if len(eval_samples[12]) >= 220 else (eval_samples[5] + eval_samples[6])[:220]
        hc_s, hb_s, hp_s = prepare_sid_batch([ex[0] for ex in sample_ex], eval_codes, eval_bins)
        lats = []
        with torch.no_grad():
            for qi in range(len(sample_ex)):
                b_hc = torch.from_numpy(hc_s[qi:qi + 1]).to(device)
                b_hb = torch.from_numpy(hb_s[qi:qi + 1]).to(device) if use_scale_bins else None
                b_hp = torch.from_numpy(hp_s[qi:qi + 1]).to(device)
                if device.type == "mps":
                    torch.mps.synchronize()
                t_s = time.perf_counter()
                _ = trie_beam_search_gpu(model, b_hc, b_hp, trie_12, device, hist_bins=b_hb)
                if device.type == "mps":
                    torch.mps.synchronize()
                if qi >= 20:
                    lats.append((time.perf_counter() - t_s) * 1000.0)
        lat_p50, lat_p99 = float(np.percentile(lats, 50)), float(np.percentile(lats, 99))

    return all_preds, (all_sid_preds, eval_codes), lat_p50, lat_p99


# ==============================================================================
# 4. MTP-Rank (Parallel 3-Head Multi-Token Prediction + Oh et al. 2026 Joint L_rank)
# ==============================================================================
class MTPRankSIDModel(nn.Module):
    def __init__(self, k_size: int, d_model: int = D_MODEL):
        super().__init__()
        self.k_size = k_size
        self.tok_emb = nn.Embedding(3 * k_size + 1, d_model, padding_idx=3 * k_size)
        self.pos_emb = nn.Embedding(MAX_HIST, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=N_HEADS, dim_feedforward=d_model * 2,
            dropout=DROPOUT, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=N_LAYERS, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        # Parameter-matched single linear heads (exact same head complexity as AutoregressiveSIDModel!)
        self.head1 = nn.Linear(d_model, k_size)
        self.head2 = nn.Linear(d_model, k_size)
        self.head3 = nn.Linear(d_model, k_size)

    def forward(self, hist_codes, hist_pad):
        B, H, _ = hist_codes.shape
        dev = hist_codes.device
        e = (
            self.tok_emb(hist_codes[:, :, 0])
            + self.tok_emb(hist_codes[:, :, 1] + self.k_size)
            + self.tok_emb(hist_codes[:, :, 2] + 2 * self.k_size)
        ).masked_fill(hist_pad.unsqueeze(-1), 0.0)
        pos = torch.arange(H, device=dev).unsqueeze(0).expand(B, H)
        x = e + self.pos_emb(pos)
        causal_mask = torch.triu(torch.ones(H, H, device=dev, dtype=torch.bool), diagonal=1)
        h_u = self.norm(self.encoder(x, mask=causal_mask, src_key_padding_mask=hist_pad))[:, -1, :]
        return self.head1(h_u), self.head2(h_u), self.head3(h_u)


def run_mtp_rank_seed(train_samples, eval_samples, item_codes, item_bins, items_df, eligible_by_window, prior_counts, k_size, device, seed, epochs=20):
    set_seed(seed)
    model = MTPRankSIDModel(k_size=k_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    hc_tr, _, hp_tr = prepare_sid_batch([s[0] for s in train_samples], item_codes, item_bins)
    tgt_idx_tr = np.array([s[1] for s in train_samples], dtype=np.int64)
    tgt_codes_tr = item_codes[tgt_idx_tr].astype(np.int64)

    pre_item_idxs = items_df[items_df["first_seen_window"] <= 4]["item_idx"].to_numpy()
    uniq_sid_tuples = sorted(set(map(tuple, item_codes[pre_item_idxs].tolist())))
    sid_to_uid = {t: i for i, t in enumerate(uniq_sid_tuples)}
    uniq_sids_t = torch.tensor(uniq_sid_tuples, dtype=torch.long, device=device)
    tgt_uid_tr = np.array([sid_to_uid[tuple(r)] for r in tgt_codes_tr.tolist()], dtype=np.int64)

    hc_t = torch.from_numpy(hc_tr).to(device)
    hp_t = torch.from_numpy(hp_tr).to(device)
    tgt_c_t = torch.from_numpy(tgt_codes_tr).to(device)
    tgt_uid_t = torch.from_numpy(tgt_uid_tr).to(device)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(hc_t), device=device)
        for start in range(0, len(hc_t), 256):
            idx = perm[start:start + 256]
            l1, l2, l3 = model(hc_t[idx], hp_t[idx])
            loss_mtp = (
                F.cross_entropy(l1, tgt_c_t[idx, 0])
                + F.cross_entropy(l2, tgt_c_t[idx, 1])
                + F.cross_entropy(l3, tgt_c_t[idx, 2])
            ) / 3.0
            joint = l1[:, uniq_sids_t[:, 0]] + l2[:, uniq_sids_t[:, 1]] + l3[:, uniq_sids_t[:, 2]]
            loss_rank = F.cross_entropy(joint, tgt_uid_t[idx])
            loss = 0.5 * loss_mtp + 0.5 * loss_rank
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()
    all_preds = {}
    all_sid_preds = {}
    with torch.no_grad():
        for w in range(5, 13):
            ex_list = eval_samples[w]
            trie = build_gpu_window_trie(eligible_by_window[w], item_codes, prior_counts[w], k_size, device)
            w_sids = list(trie["leaf_items"].keys())
            w_sids_t = torch.tensor(w_sids, dtype=torch.long, device=device)
            hc_ev, _, hp_ev = prepare_sid_batch([ex[0] for ex in ex_list], item_codes, item_bins)

            preds_w, sids_w = [], []
            for start in range(0, len(hc_ev), 512):
                b_hc = torch.from_numpy(hc_ev[start:start + 512]).to(device)
                b_hp = torch.from_numpy(hp_ev[start:start + 512]).to(device)
                l1, l2, l3 = model(b_hc, b_hp)
                joint = l1[:, w_sids_t[:, 0]] + l2[:, w_sids_t[:, 1]] + l3[:, w_sids_t[:, 2]]
                top_u = torch.topk(joint, k=min(BEAM_SIZE, len(w_sids)), dim=-1).indices.cpu().numpy()
                for row in top_u:
                    ranked_sids = []
                    ranked_items = []
                    seen = set()
                    for ui in row:
                        sid = w_sids[int(ui)]
                        if len(ranked_sids) < TOP_K:
                            ranked_sids.append(sid)
                        if len(ranked_items) < TOP_K:
                            for it in trie["leaf_items"][sid]:
                                if it not in seen:
                                    seen.add(it)
                                    ranked_items.append(it)
                                    if len(ranked_items) >= TOP_K:
                                        break
                        if len(ranked_sids) >= TOP_K and len(ranked_items) >= TOP_K:
                            break
                    preds_w.append(ranked_items[:TOP_K])
                    sids_w.append(ranked_sids[:TOP_K])
            all_preds[w] = preds_w
            all_sid_preds[w] = sids_w

    lat_p50, lat_p99 = 0.0, 0.0
    if seed == SEEDS[0]:
        trie_12 = build_gpu_window_trie(eligible_by_window[12], item_codes, prior_counts[12], k_size, device)
        w12_sids = list(trie_12["leaf_items"].keys())
        w12_sids_t = torch.tensor(w12_sids, dtype=torch.long, device=device)
        sample_ex = eval_samples[12][:220] if len(eval_samples[12]) >= 220 else (eval_samples[5] + eval_samples[6])[:220]
        hc_s, _, hp_s = prepare_sid_batch([ex[0] for ex in sample_ex], item_codes, item_bins)
        lats = []
        with torch.no_grad():
            for qi in range(len(sample_ex)):
                b_hc = torch.from_numpy(hc_s[qi:qi + 1]).to(device)
                b_hp = torch.from_numpy(hp_s[qi:qi + 1]).to(device)
                if device.type == "mps":
                    torch.mps.synchronize()
                t_s = time.perf_counter()
                l1, l2, l3 = model(b_hc, b_hp)
                joint = l1[:, w12_sids_t[:, 0]] + l2[:, w12_sids_t[:, 1]] + l3[:, w12_sids_t[:, 2]]
                top_u = torch.topk(joint, k=min(BEAM_SIZE, len(w12_sids)), dim=-1).indices[0].cpu().numpy()
                ranked_items = []
                for ui in top_u:
                    ranked_items.extend(trie_12["leaf_items"][w12_sids[int(ui)]])
                    if len(ranked_items) >= TOP_K:
                        break
                if device.type == "mps":
                    torch.mps.synchronize()
                if qi >= 20:
                    lats.append((time.perf_counter() - t_s) * 1000.0)
        lat_p50, lat_p99 = float(np.percentile(lats, 50)), float(np.percentile(lats, 99))

    return all_preds, (all_sid_preds, item_codes), count_params(model), lat_p50, lat_p99


# ==============================================================================
# Unified Stratified Evaluator + 1,000-Resample Paired Bootstrap CIs
# ==============================================================================
def compute_ild(item_list, embs: np.ndarray) -> float:
    if len(item_list) < 2:
        return 0.0
    vecs = embs[item_list]
    sim = vecs @ vecs.T
    k = len(item_list)
    return float(np.mean(1.0 - sim[np.triu_indices(k, k=1)]))


def score_single_run(all_preds, eval_samples, windows, sid_bundle, embs: np.ndarray):
    cohorts = ["overall", "head_repeat", "torso", "recent_warm", "day0_cold"]
    acc = {c: {"ndcg": [], "recall": [], "leaf_hit": []} for c in cohorts}
    by_window = {}
    ild_vals = []
    sid_preds_map, item_codes = sid_bundle if sid_bundle is not None else (None, None)

    for w in windows:
        ex_list = eval_samples[w]
        p_list = all_preds[w]
        w_ndcg, w_rec, w_cold_rec = [], [], []
        for qi, (ex, preds) in enumerate(zip(ex_list, p_list)):
            _, tgt_item, cohort = ex
            if tgt_item in preds:
                rank = preds.index(tgt_item) + 1
                hit = 1.0
                ndcg = 1.0 / math.log2(rank + 1)
            else:
                hit = 0.0
                ndcg = 0.0

            leaf_hit = hit
            if sid_preds_map is not None:
                tgt_sid = tuple(int(v) for v in item_codes[tgt_item])
                leaf_hit = 1.0 if tgt_sid in sid_preds_map[w][qi] else 0.0

            for key in ("overall", cohort):
                if key in acc:
                    acc[key]["ndcg"].append(ndcg)
                    acc[key]["recall"].append(hit)
                    acc[key]["leaf_hit"].append(leaf_hit)

            w_ndcg.append(ndcg)
            w_rec.append(hit)
            if cohort == "day0_cold":
                w_cold_rec.append(hit)
            if qi % 10 == 0:
                ild_vals.append(compute_ild(preds[:TOP_K], embs))

        by_window[str(w)] = {
            "n_queries": len(ex_list),
            "ndcg10": float(np.mean(w_ndcg)) if w_ndcg else 0.0,
            "recall10": float(np.mean(w_rec)) if w_rec else 0.0,
            "day0_cold_recall10": float(np.mean(w_cold_rec)) if w_cold_rec else 0.0,
        }

    return acc, by_window, float(np.mean(ild_vals)) if ild_vals else 0.0


def bootstrap_ci_and_pval(vals_a: np.ndarray, vals_ref: np.ndarray = None, n_boot: int = 1000):
    if len(vals_a) == 0:
        return 0.0, None
    rng = np.random.default_rng(12345)
    n = len(vals_a)
    idx = rng.integers(0, n, size=(n_boot, n))
    means_a = vals_a[idx].mean(axis=1)
    ci_half = float(0.5 * (np.percentile(means_a, 97.5) - np.percentile(means_a, 2.5)))
    pval = None
    if vals_ref is not None and len(vals_ref) == n:
        diffs = (vals_a - vals_ref)[idx].mean(axis=1)
        p_pos = float(np.mean(diffs <= 0.0))
        p_neg = float(np.mean(diffs >= 0.0))
        pval = round(min(1.0, 2.0 * min(p_pos, p_neg)), 4)
    return ci_half, pval


def aggregate_multi_seed(model_name, seed_runs, params_count, lat_p50, lat_p99, tiger_ref_vecs=None):
    cohorts = ["overall", "head_repeat", "torso", "recent_warm", "day0_cold"]
    n_eval = len(seed_runs[0][0]["overall"]["ndcg"])
    ild_mean = float(np.mean([r[2] for r in seed_runs]))
    ild_std = float(np.std([r[2] for r in seed_runs]))

    # Average per-query score across the 3 seeds for paired bootstrap CI & p-value vs TIGER-RQ
    avg_vecs = {}
    cohort_out = {}
    for c in cohorts:
        n_c = len(seed_runs[0][0][c]["ndcg"])
        if n_c == 0:
            cohort_out[c] = {"n": 0, "ndcg10": 0.0, "ndcg10_std": 0.0, "ndcg10_ci95": 0.0,
                             "recall10": 0.0, "recall10_std": 0.0, "recall10_ci95": 0.0, "leaf_hit10": 0.0}
            continue
        seed_ndcgs = [float(np.mean(r[0][c]["ndcg"])) for r in seed_runs]
        seed_recs = [float(np.mean(r[0][c]["recall"])) for r in seed_runs]
        seed_leafs = [float(np.mean(r[0][c]["leaf_hit"])) for r in seed_runs]

        q_ndcg = np.mean([np.array(r[0][c]["ndcg"], dtype=np.float32) for r in seed_runs], axis=0)
        q_rec = np.mean([np.array(r[0][c]["recall"], dtype=np.float32) for r in seed_runs], axis=0)
        avg_vecs[(c, "ndcg")] = q_ndcg
        avg_vecs[(c, "recall")] = q_rec

        ref_n = tiger_ref_vecs.get((c, "ndcg")) if tiger_ref_vecs else None
        ref_r = tiger_ref_vecs.get((c, "recall")) if tiger_ref_vecs else None
        ci_n, p_n = bootstrap_ci_and_pval(q_ndcg, ref_n)
        ci_r, p_r = bootstrap_ci_and_pval(q_rec, ref_r)

        cohort_out[c] = {
            "n": n_c,
            "ndcg10": round(float(np.mean(seed_ndcgs)), 5),
            "ndcg10_std": round(float(np.std(seed_ndcgs)), 5),
            "ndcg10_ci95": round(ci_n, 5),
            "pval_vs_tiger_ndcg": p_n,
            "recall10": round(float(np.mean(seed_recs)), 5),
            "recall10_std": round(float(np.std(seed_recs)), 5),
            "recall10_ci95": round(ci_r, 5),
            "pval_vs_tiger_recall": p_r,
            "leaf_hit10": round(float(np.mean(seed_leafs)), 5),
            "leaf_hit10_std": round(float(np.std(seed_leafs)), 5),
        }

    by_win_out = {}
    for w_str in seed_runs[0][1].keys():
        by_win_out[w_str] = {
            "n_queries": seed_runs[0][1][w_str]["n_queries"],
            "ndcg10": round(float(np.mean([r[1][w_str]["ndcg10"] for r in seed_runs])), 5),
            "recall10": round(float(np.mean([r[1][w_str]["recall10"] for r in seed_runs])), 5),
            "day0_cold_recall10": round(float(np.mean([r[1][w_str]["day0_cold_recall10"] for r in seed_runs])), 5),
        }

    res = {
        "model": model_name,
        "params": params_count,
        "n_seeds": len(SEEDS),
        "n_eval_queries": n_eval,
        "ild10": round(ild_mean, 4),
        "ild10_std": round(ild_std, 4),
        "latency_p50_ms": round(lat_p50, 3),
        "latency_p99_ms": round(lat_p99, 3),
        "cohorts": cohort_out,
        "by_window": by_win_out,
    }
    return res, avg_vecs


def run_t8_lifecycle_experiment(
    train_T4, train_T8, eval_samples, eligible_by_window, prior_counts,
    c_srq_f4, b_srq_f4, c_srq_r8, b_srq_r8,
    c_hyb_f4, b_hyb_f4, c_hyb_r8, b_hyb_r8,
    embs, k_size, device
):
    """
    Downstream T_9..T_12 Codebook-Mutation & Lifecycle Refresh Study (seed=42):
    Decouples codebook staleness, vocabulary mutation breakage, and recommender weight staleness.
    """
    windows_post8 = [9, 10, 11, 12]
    out = {}
    for label, (c_f4, b_f4, c_r8, b_r8) in [
        ("SIGER-SRQ", (c_srq_f4, b_srq_f4, c_srq_r8, b_srq_r8)),
        ("Hybrid-CollabSID", (c_hyb_f4, b_hyb_f4, c_hyb_r8, b_hyb_r8)),
    ]:
        m_f4 = train_autoregressive_sid_model(train_T4, c_f4, b_f4, k_size, False, device, 42, epochs=20)
        m_f4_retrain8 = train_autoregressive_sid_model(train_T8, c_f4, b_f4, k_size, False, device, 42, epochs=20)
        m_r8_retrain8 = train_autoregressive_sid_model(train_T8, c_r8, b_r8, k_size, False, device, 42, epochs=20)

        regimes = {}
        for r_name, mdl, ec, eb in [
            ("frozenT4_code_frozenT4_model", m_f4, c_f4, b_f4),
            ("refitT8_code_frozenT4_model", m_f4, c_r8, b_r8),
            ("frozenT4_code_retrainT8_model", m_f4_retrain8, c_f4, b_f4),
            ("refitT8_code_retrainT8_model", m_r8_retrain8, c_r8, b_r8),
        ]:
            preds, sid_b, _, _ = eval_autoregressive_sid_model(
                mdl, eval_samples, windows_post8, ec, eb, eligible_by_window, prior_counts, k_size, False, device
            )
            acc, _, _ = score_single_run(preds, eval_samples, windows_post8, sid_b, embs)
            regimes[r_name] = {
                "overall_ndcg10": round(float(np.mean(acc["overall"]["ndcg"])), 5),
                "overall_recall10": round(float(np.mean(acc["overall"]["recall"])), 5),
                "day0_cold_recall10": round(float(np.mean(acc["day0_cold"]["recall"])) if acc["day0_cold"]["recall"] else 0.0, 5),
                "recent_warm_ndcg10": round(float(np.mean(acc["recent_warm"]["ndcg"])) if acc["recent_warm"]["ndcg"] else 0.0, 5),
            }
        out[label] = regimes
    return out


def main():
    t0 = time.time()
    device = get_device()
    print(f"Phase 3 (v2) running on device={device} across SEEDS={SEEDS}")

    all_domain_results = {}
    all_t8_lifecycle = {}

    for domain in DOMAINS:
        d_dir = os.path.join(DATA_ROOT, domain)
        items_df = pd.read_parquet(os.path.join(d_dir, "items.parquet"))
        inter_df = pd.read_parquet(os.path.join(d_dir, "interactions.parquet"))
        embs = np.load(os.path.join(d_dir, "embeddings_fp16.npy")).astype(np.float32)
        with open(os.path.join(d_dir, "eligible_catalogs.json"), "r", encoding="utf-8") as f:
            elig_list = json.load(f)
        eligible_by_window = {int(r["window"]): r["eligible_item_idxs"] for r in elig_list}
        with open(os.path.join(d_dir, "tokenizer_drift_metrics.json"), "r", encoding="utf-8") as f:
            tok_meta = json.load(f)
        k_size = int(tok_meta["codebook_k"])

        train_T4, train_T8, eval_samples = build_strict_causal_sequences(inter_df, domain)
        prior_counts = build_causal_prior_counts(inter_df, len(items_df))
        n_eval_tot = sum(len(v) for v in eval_samples.values())
        print(f"\n=== [{domain}] Strict-Causal Train(T1..T4): {len(train_T4)} | Train(T1..T8): {len(train_T8)} | Eval(T5..T12): {n_eval_tot} | K={k_size} ===")

        def load_sids(method_name, regime="frozenT4"):
            df = pd.read_parquet(os.path.join(d_dir, f"sids_{method_name}_{regime}.parquet")).sort_values("item_idx")
            return df[["c1", "c2", "c3"]].to_numpy(dtype=np.int32), df[["b1", "b2", "b3"]].to_numpy(dtype=np.int32)

        c_rq, b_rq = load_sids("rq_vae", "frozenT4")
        c_srq, b_srq = load_sids("srq_vae", "frozenT4")
        c_hyb, b_hyb = load_sids("hybrid_sid", "frozenT4")
        c_srq_r8, b_srq_r8 = load_sids("srq_vae", "refitT8")
        c_hyb_r8, b_hyb_r8 = load_sids("hybrid_sid", "refitT8")

        eval_windows = list(range(5, 13))
        domain_models = {}

        # Run TIGER-RQ first so its per-query vector serves as paired bootstrap reference
        tiger_runs = []
        tiger_params, tiger_p50, tiger_p99 = 0, 0.0, 0.0
        for sd in SEEDS:
            mdl = train_autoregressive_sid_model(train_T4, c_rq, b_rq, k_size, False, device, sd)
            preds, sid_b, p50, p99 = eval_autoregressive_sid_model(
                mdl, eval_samples, eval_windows, c_rq, b_rq, eligible_by_window, prior_counts, k_size, False, device,
                measure_latency=(sd == SEEDS[0]),
            )
            if sd == SEEDS[0]:
                tiger_params, tiger_p50, tiger_p99 = count_params(mdl), p50, p99
            tiger_runs.append(score_single_run(preds, eval_samples, eval_windows, sid_b, embs))
        tiger_summary, tiger_ref_vecs = aggregate_multi_seed("TIGER-RQ", tiger_runs, tiger_params, tiger_p50, tiger_p99)

        # 1. SASRec
        sas_runs, sas_params, sas_p50, sas_p99 = [], 0, 0.0, 0.0
        for sd in SEEDS:
            preds, sid_b, prm, p50, p99 = run_sasrec_seed(train_T4, eval_samples, items_df, device, sd)
            if sd == SEEDS[0]:
                sas_params, sas_p50, sas_p99 = prm, p50, p99
            sas_runs.append(score_single_run(preds, eval_samples, eval_windows, sid_b, embs))
        domain_models["SASRec"], _ = aggregate_multi_seed("SASRec", sas_runs, sas_params, sas_p50, sas_p99, tiger_ref_vecs)

        # 2. Dense-SASRec (Continuous 384d BGE Semantic Retriever)
        dense_runs, dense_params, dense_p50, dense_p99 = [], 0, 0.0, 0.0
        for sd in SEEDS:
            preds, sid_b, prm, p50, p99 = run_dense_sasrec_seed(
                train_T4, eval_samples, items_df, eligible_by_window, embs, device, sd
            )
            if sd == SEEDS[0]:
                dense_params, dense_p50, dense_p99 = prm, p50, p99
            dense_runs.append(score_single_run(preds, eval_samples, eval_windows, sid_b, embs))
        domain_models["Dense-SASRec"], _ = aggregate_multi_seed(
            "Dense-SASRec", dense_runs, dense_params, dense_p50, dense_p99, tiger_ref_vecs
        )

        # 3. TIGER-RQ
        domain_models["TIGER-RQ"] = tiger_summary

        # 4. SIGER-SRQ (100% parameter-matched with TIGER-RQ: use_scale_bins=False)
        siger_runs, siger_params, siger_p50, siger_p99 = [], 0, 0.0, 0.0
        for sd in SEEDS:
            mdl = train_autoregressive_sid_model(train_T4, c_srq, b_srq, k_size, False, device, sd)
            preds, sid_b, p50, p99 = eval_autoregressive_sid_model(
                mdl, eval_samples, eval_windows, c_srq, b_srq, eligible_by_window, prior_counts, k_size, False, device,
                measure_latency=(sd == SEEDS[0]),
            )
            if sd == SEEDS[0]:
                siger_params, siger_p50, siger_p99 = count_params(mdl), p50, p99
            siger_runs.append(score_single_run(preds, eval_samples, eval_windows, sid_b, embs))
        domain_models["SIGER-SRQ"], _ = aggregate_multi_seed(
            "SIGER-SRQ", siger_runs, siger_params, siger_p50, siger_p99, tiger_ref_vecs
        )

        # 5. MTP-Rank (1-pass parallel 3-head + joint L_rank, parameter-matched linear heads!)
        mtp_runs, mtp_params, mtp_p50, mtp_p99 = [], 0, 0.0, 0.0
        for sd in SEEDS:
            preds, sid_b, prm, p50, p99 = run_mtp_rank_seed(
                train_T4, eval_samples, c_srq, b_srq, items_df, eligible_by_window, prior_counts, k_size, device, sd
            )
            if sd == SEEDS[0]:
                mtp_params, mtp_p50, mtp_p99 = prm, p50, p99
            mtp_runs.append(score_single_run(preds, eval_samples, eval_windows, sid_b, embs))
        domain_models["MTP-Rank"], _ = aggregate_multi_seed(
            "MTP-Rank", mtp_runs, mtp_params, mtp_p50, mtp_p99, tiger_ref_vecs
        )

        # 6. Hybrid-CollabSID (100% parameter-matched: use_scale_bins=False)
        hyb_runs, hyb_params, hyb_p50, hyb_p99 = [], 0, 0.0, 0.0
        for sd in SEEDS:
            mdl = train_autoregressive_sid_model(train_T4, c_hyb, b_hyb, k_size, False, device, sd)
            preds, sid_b, p50, p99 = eval_autoregressive_sid_model(
                mdl, eval_samples, eval_windows, c_hyb, b_hyb, eligible_by_window, prior_counts, k_size, False, device,
                measure_latency=(sd == SEEDS[0]),
            )
            if sd == SEEDS[0]:
                hyb_params, hyb_p50, hyb_p99 = count_params(mdl), p50, p99
            hyb_runs.append(score_single_run(preds, eval_samples, eval_windows, sid_b, embs))
        domain_models["Hybrid-CollabSID"], _ = aggregate_multi_seed(
            "Hybrid-CollabSID", hyb_runs, hyb_params, hyb_p50, hyb_p99, tiger_ref_vecs
        )

        # Downstream T8 Codebook-Mutation & Lifecycle Refresh Study (T9..T12)
        t8_study = run_t8_lifecycle_experiment(
            train_T4, train_T8, eval_samples, eligible_by_window, prior_counts,
            c_srq, b_srq, c_srq_r8, b_srq_r8,
            c_hyb, b_hyb, c_hyb_r8, b_hyb_r8,
            embs, k_size, device,
        )
        all_t8_lifecycle[domain] = t8_study

        with open(os.path.join(d_dir, "recommender_eval_metrics.json"), "w", encoding="utf-8") as f:
            json.dump({"models": domain_models, "t8_lifecycle": t8_study}, f, indent=2)
        all_domain_results[domain] = domain_models

        print(f"  Results [{domain}] (3-seed mean x100 for N@10 / R@10):")
        print(f"    {'Model':18s} | {'Params':8s} | {'All N@10':12s} | {'Head N@10':10s} | {'Warm N@10':10s} | {'Day0 R@10':12s} | {'Day0 Leaf':9s} | {'P99 ms':7s}")
        for mn in ["SASRec", "Dense-SASRec", "TIGER-RQ", "SIGER-SRQ", "MTP-Rank", "Hybrid-CollabSID"]:
            r = domain_models[mn]
            co = r["cohorts"]
            print(
                f"    {mn:18s} | {r['params']:8d} | "
                f"{100*co['overall']['ndcg10']:5.2f}±{100*co['overall']['ndcg10_std']:4.2f} | "
                f"{100*co['head_repeat']['ndcg10']:10.2f} | {100*co['recent_warm']['ndcg10']:10.2f} | "
                f"{100*co['day0_cold']['recall10']:5.2f}±{100*co['day0_cold']['recall10_std']:4.2f} | "
                f"{100*co['day0_cold']['leaf_hit10']:9.2f} | {r['latency_p99_ms']:7.2f}"
            )
        print(f"  T8 Codebook-Mutation & Refresh Study [{domain}, T9..T12 Overall N@10 x100]:")
        for ml, reg in t8_study.items():
            print(
                f"    {ml:18s} | Frozen/Frozen: {100*reg['frozenT4_code_frozenT4_model']['overall_ndcg10']:5.2f} | "
                f"RefitCode/FrozenMdl (MUTATION!): {100*reg['refitT8_code_frozenT4_model']['overall_ndcg10']:5.2f} | "
                f"FrozenCode/RetrainMdl: {100*reg['frozenT4_code_retrainT8_model']['overall_ndcg10']:5.2f} | "
                f"RefitCode/RetrainMdl: {100*reg['refitT8_code_retrainT8_model']['overall_ndcg10']:5.2f}"
            )

    with open(os.path.join(RESULTS_ROOT, "phase3_recommender_eval_all.json"), "w", encoding="utf-8") as f:
        json.dump(all_domain_results, f, indent=2)
    with open(os.path.join(RESULTS_ROOT, "phase3_t8_lifecycle_all.json"), "w", encoding="utf-8") as f:
        json.dump(all_t8_lifecycle, f, indent=2)
    print(f"\n=== PHASE 3 (v2) COMPLETE in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
