"""
Phase 3: DriftSID-Bench 5 Reference Recommender Baselines & Stratified Causal Evaluation
Runs locally on Apple Silicon MPS (or CUDA/CPU fallback) with deterministic seeds.

Models evaluated strictly on identical causal chronological queries in T_5 .. T_12
(history strictly before target timestamp; candidate trie constrained to first_seen_window <= w):
  1. SASRec            - Atomic Item-ID Causal Transformer baseline (trained on T_1..T_4)
  2. TIGER-RQ          - Single-Head Autoregressive Transformer + Trie Beam Search (RQ-VAE SIDs)
  3. SIGER-SRQ         - Single-Head Autoregressive Transformer + Trie Beam Search (SRQ-VAE SIDs)
  4. MTP-Rank          - Parallel 3-Head Multi-Token Prediction + Netflix L_rank (SRQ-VAE SIDs)
  5. Hybrid-CollabSID  - Single-Head Autoregressive Transformer + Trie Beam Search (Hybrid SIDs)

Metrics logged per domain & per window T_5..T_12:
  - Overall NDCG@10, Recall@10, LeafHit@10
  - Head-Repeat NDCG@10 / Recall@10 (MemOPSD memorization stress test)
  - Torso NDCG@10 / Recall@10
  - Recent-Warm NDCG@10 / Recall@10
  - Day-0 Cold NDCG@10 / Recall@10 / LeafHit@10
  - Intra-List Diversity (ILD@10 via real bge-small-en-v1.5 cosine distance)
  - Real measured decode latency P50 / P99 (ms/query)
"""
import json
import math
import os
import time
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = "/Users/rishabhmisra/Documents/website/DriftSID-Bench"
DATA_ROOT = os.path.join(REPO_ROOT, "data")
RESULTS_ROOT = os.path.join(REPO_ROOT, "results")
os.makedirs(RESULTS_ROOT, exist_ok=True)

SEED = 42
DOMAINS = ["fashion", "media", "knowledge"]
MAX_HIST = 16
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 2
DROPOUT = 0.15
BEAM_SIZE = 16
TOP_K = 10
MAX_EVAL_PER_WINDOW = 500  # 500 x 8 windows = 4,000 paired causal queries per domain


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


def build_causal_sequences(inter_df: pd.DataFrame):
    """
    Build strictly causal training examples (T_1..T_4) and evaluation examples (T_5..T_12).
    Guarantees every history item has timestamp < target_timestamp (or strictly earlier order within T_1..T_4).
    """
    inter_df = inter_df.sort_values(["user_idx", "timestamp", "item_idx"]).reset_index(drop=True)
    train_samples = []  # (hist_item_idxs, target_item_idx)
    eval_by_window = defaultdict(list)  # w -> [(hist_item_idxs, target_item_idx, cohort)]

    for _, grp in inter_df.groupby("user_idx", sort=False):
        items = grp["item_idx"].to_numpy()
        times = grp["timestamp"].to_numpy()
        wins = grp["window"].to_numpy()
        cohorts = grp["cohort"].to_numpy()

        for pos in range(1, len(items)):
            w = int(wins[pos])
            t = times[pos]
            # Strict past items with timestamp < t (fallback to earlier index only inside T_1..T_4 training)
            if w <= 4:
                hist = items[max(0, pos - MAX_HIST):pos]
                if len(hist) >= 1:
                    train_samples.append((hist.tolist(), int(items[pos])))
            else:
                # Strictly past timestamps only (zero same-day leakage in eval!)
                strict_mask = times[:pos] < t
                past = items[:pos][strict_mask]
                if len(past) >= 1:
                    eval_by_window[w].append((past[-MAX_HIST:].tolist(), int(items[pos]), str(cohorts[pos])))

    # Deterministic stratified subsample per window so every cohort (including day0_cold & head_repeat) is well represented
    rng = np.random.default_rng(SEED)
    eval_samples = {}
    for w in range(5, 13):
        pool = eval_by_window[w]
        if len(pool) <= MAX_EVAL_PER_WINDOW:
            eval_samples[w] = pool
        else:
            # Proportional stratified sampling by cohort
            by_c = defaultdict(list)
            for idx, ex in enumerate(pool):
                by_c[ex[2]].append(idx)
            chosen_idxs = []
            for c_name, idxs in sorted(by_c.items()):
                quota = max(1, int(round(MAX_EVAL_PER_WINDOW * len(idxs) / len(pool))))
                quota = min(quota, len(idxs))
                sel = rng.choice(idxs, size=quota, replace=False).tolist()
                chosen_idxs.extend(sel)
            chosen_idxs = sorted(chosen_idxs[:MAX_EVAL_PER_WINDOW])
            eval_samples[w] = [pool[i] for i in chosen_idxs]

    return train_samples, eval_samples


def build_causal_prior_counts(inter_df: pd.DataFrame, n_items: int):
    """For each window w in 5..12, item interaction counts strictly from windows < w (zero leakage)."""
    priors = {}
    for w in range(5, 13):
        cnt = np.zeros(n_items, dtype=np.int32)
        sub = inter_df[inter_df["window"] < w]["item_idx"].value_counts()
        if len(sub) > 0:
            cnt[sub.index.to_numpy()] = sub.to_numpy()
        priors[w] = cnt
    return priors


# ==============================================================================
# 1. SASRec (Atomic Item-ID Causal Transformer)
# ==============================================================================
class SASRecModel(nn.Module):
    def __init__(self, n_pre_items: int, d_model: int = D_MODEL):
        super().__init__()
        self.pad_id = n_pre_items
        self.unk_id = n_pre_items + 1
        self.item_emb = nn.Embedding(n_pre_items + 2, d_model, padding_idx=self.pad_id)
        self.pos_emb = nn.Embedding(MAX_HIST, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=N_HEADS, dim_feedforward=d_model * 2,
            dropout=DROPOUT, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=N_LAYERS)
        self.norm = nn.LayerNorm(d_model)
        self.n_pre_items = n_pre_items

    def forward(self, seq: torch.Tensor):
        B, T = seq.shape
        pos = torch.arange(T, device=seq.device).unsqueeze(0).expand(B, T)
        x = self.item_emb(seq) + self.pos_emb(pos)
        key_pad = seq == self.pad_id
        # Causal attention mask
        causal_mask = torch.triu(torch.ones(T, T, device=seq.device, dtype=torch.bool), diagonal=1)
        h = self.encoder(x, mask=causal_mask, src_key_padding_mask=key_pad)
        # Extract last non-pad hidden state (right-aligned padding makes position -1 valid!)
        h_last = self.norm(h[:, -1, :])
        logits = torch.matmul(h_last, self.item_emb.weight[:self.n_pre_items].t())
        return logits


def pad_left(seq_list, max_len: int, pad_val: int):
    arr = np.full((len(seq_list), max_len), pad_val, dtype=np.int64)
    for i, s in enumerate(seq_list):
        s_cut = s[-max_len:]
        arr[i, max_len - len(s_cut):] = s_cut
    return arr


def train_and_eval_sasrec(
    train_samples,
    eval_samples,
    items_df: pd.DataFrame,
    embs: np.ndarray,
    device: torch.device,
    epochs: int = 20,
):
    set_seed(SEED)
    pre_items = items_df[items_df["first_seen_window"] <= 4]["item_idx"].to_numpy()
    n_pre = int(pre_items.max()) + 1  # items_df sorted by first_seen_window so pre_items are 0..n_pre-1
    assert len(pre_items) == n_pre, "Expected pre-cutoff items to occupy contiguous 0..n_pre-1 indices"

    model = SASRecModel(n_pre_items=n_pre).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    X_tr = pad_left([s[0] for s in train_samples], MAX_HIST, model.pad_id)
    y_tr = np.array([s[1] for s in train_samples], dtype=np.int64)
    # Keep only targets within 0..n_pre-1 (always true for T_1..T_4)
    X_tr_t = torch.from_numpy(X_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)

    bs = 256
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X_tr_t), device=device)
        for start in range(0, len(X_tr_t), bs):
            idx = perm[start:start + bs]
            logits = model(X_tr_t[idx])
            loss = F.cross_entropy(logits, y_tr_t[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()
    all_preds = {}
    latencies_ms = []
    with torch.no_grad():
        for w in range(5, 13):
            ex_list = eval_samples[w]
            if not ex_list:
                all_preds[w] = []
                continue
            mapped_hists = [[i if i < n_pre else model.unk_id for i in ex[0]] for ex in ex_list]
            X_ev = torch.from_numpy(pad_left(mapped_hists, MAX_HIST, model.pad_id)).to(device)
            preds_w = []
            for start in range(0, len(X_ev), 256):
                bx = X_ev[start:start + 256]
                logits = model(bx)
                top_idx = torch.topk(logits, k=min(TOP_K, n_pre), dim=-1).indices.cpu().numpy()
                preds_w.extend(top_idx.tolist())
            all_preds[w] = preds_w

        # Real single-query decode latency benchmark (100 queries)
        sample_ex = eval_samples[12][:100] if len(eval_samples[12]) >= 100 else eval_samples[5][:100]
        if sample_ex:
            for ex in sample_ex:
                h_map = [i if i < n_pre else model.unk_id for i in ex[0]]
                bx = torch.from_numpy(pad_left([h_map], MAX_HIST, model.pad_id)).to(device)
                if device.type == "mps":
                    torch.mps.synchronize()
                t_s = time.perf_counter()
                logits = model(bx)
                _ = torch.topk(logits, k=min(TOP_K, n_pre), dim=-1).indices
                if device.type == "mps":
                    torch.mps.synchronize()
                latencies_ms.append((time.perf_counter() - t_s) * 1000.0)

    return score_predictions("SASRec", all_preds, eval_samples, None, embs, latencies_ms)


# ==============================================================================
# 2. Autoregressive Generative Semantic-ID Transformer (TIGER-RQ / SIGER-SRQ / Hybrid)
# ==============================================================================
class AutoregressiveSIDModel(nn.Module):
    """
    Exact TIGER-style causal Semantic-ID Transformer:
      - History items are encoded into item-level representations by summing their 3 level-offset SID embeddings
        (plus optional scale-bin embedding for SRQ-VAE) so history stays compact (<=16 tokens).
      - Target item is decoded autoregressively across 3 steps:
          Step 0: [BOS] -> predicts c_1 in [0..K-1]
          Step 1: [BOS, c_1] -> predicts c_2 in [0..K-1]
          Step 2: [BOS, c_1, c_2] -> predicts c_3 in [0..K-1]
    """
    def __init__(self, k_size: int, d_model: int = D_MODEL, use_scale_bins: bool = False):
        super().__init__()
        self.k_size = k_size
        self.use_scale_bins = use_scale_bins
        # Token vocab:
        # 0..K-1: L1, K..2K-1: L2, 2K..3K-1: L3, 3K: BOS, 3K+1: PAD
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
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=N_LAYERS)
        self.norm = nn.LayerNorm(d_model)
        self.head_l1 = nn.Linear(d_model, k_size)
        self.head_l2 = nn.Linear(d_model, k_size)
        self.head_l3 = nn.Linear(d_model, k_size)

    def encode_history(self, hist_codes: torch.Tensor, hist_pad_mask: torch.Tensor, hist_bins=None):
        """
        hist_codes: [B, H, 3] with raw code values 0..K-1
        hist_pad_mask: [B, H] True where padded
        """
        B, H, _ = hist_codes.shape
        c1 = hist_codes[:, :, 0]
        c2 = hist_codes[:, :, 1] + self.k_size
        c3 = hist_codes[:, :, 2] + 2 * self.k_size
        e = self.tok_emb(c1) + self.tok_emb(c2) + self.tok_emb(c3)
        if self.use_scale_bins and hist_bins is not None:
            b1 = hist_bins[:, :, 0]
            b2 = hist_bins[:, :, 1] + 16
            b3 = hist_bins[:, :, 2] + 32
            e = e + 0.25 * (self.scale_emb(b1) + self.scale_emb(b2) + self.scale_emb(b3))
        e = e.masked_fill(hist_pad_mask.unsqueeze(-1), 0.0)
        return e

    def forward_train(self, hist_codes, hist_pad_mask, tgt_codes, hist_bins=None):
        """Teacher-forced causal forward pass predicting (c1, c2, c3) in parallel via causal mask."""
        B, H, _ = hist_codes.shape
        dev = hist_codes.device
        h_emb = self.encode_history(hist_codes, hist_pad_mask, hist_bins)
        bos_e = self.tok_emb(torch.full((B, 1), self.bos_tok, dtype=torch.long, device=dev))
        c1_e = self.tok_emb(tgt_codes[:, 0:1])
        c2_e = self.tok_emb(tgt_codes[:, 1:2] + self.k_size)

        seq = torch.cat([h_emb, bos_e, c1_e, c2_e], dim=1)  # [B, H+3, D]
        T = seq.shape[1]
        pos = torch.arange(T, device=dev).unsqueeze(0).expand(B, T)
        seq = seq + self.pos_emb(pos)

        pad_mask = torch.cat([hist_pad_mask, torch.zeros((B, 3), dtype=torch.bool, device=dev)], dim=1)
        causal_mask = torch.triu(torch.ones(T, T, device=dev, dtype=torch.bool), diagonal=1)
        out = self.norm(self.transformer(seq, mask=causal_mask, src_key_padding_mask=pad_mask))

        l1 = self.head_l1(out[:, H, :])
        l2 = self.head_l2(out[:, H + 1, :])
        l3 = self.head_l3(out[:, H + 2, :])
        return l1, l2, l3

    def decode_step(self, h_emb, hist_pad_mask, prefix_tokens):
        """
        prefix_tokens: list of [B, 1] token embeddings after history (starts with [bos_e])
        Returns logits for next level (step = len(prefix_tokens) - 1 in {0, 1, 2}).
        """
        B, H, _ = h_emb.shape
        dev = h_emb.device
        seq = torch.cat([h_emb] + prefix_tokens, dim=1)
        T = seq.shape[1]
        pos = torch.arange(T, device=dev).unsqueeze(0).expand(B, T)
        seq = seq + self.pos_emb(pos)
        n_pref = len(prefix_tokens)
        pad_mask = torch.cat([hist_pad_mask, torch.zeros((B, n_pref), dtype=torch.bool, device=dev)], dim=1)
        causal_mask = torch.triu(torch.ones(T, T, device=dev, dtype=torch.bool), diagonal=1)
        out = self.norm(self.transformer(seq, mask=causal_mask, src_key_padding_mask=pad_mask))
        last = out[:, -1, :]
        step = n_pref - 1
        if step == 0:
            return self.head_l1(last)
        if step == 1:
            return self.head_l2(last)
        return self.head_l3(last)


def build_window_trie(eligible_idxs, item_codes: np.ndarray, prior_counts: np.ndarray):
    """
    Build catalog-aware prefix trie strictly over eligible_idxs (first_seen_window <= w):
      - valid_c1: list of valid c1
      - valid_c2[c1]: list of valid c2
      - valid_c3[(c1, c2)]: list of valid c3
      - leaf_items[(c1, c2, c3)]: list of eligible item_idxs ordered strictly by causal prior count (window < w)
    """
    valid_c1 = set()
    valid_c2 = defaultdict(set)
    valid_c3 = defaultdict(set)
    leaf_items = defaultdict(list)

    for idx in eligible_idxs:
        c1, c2, c3 = int(item_codes[idx, 0]), int(item_codes[idx, 1]), int(item_codes[idx, 2])
        valid_c1.add(c1)
        valid_c2[c1].add(c2)
        valid_c3[(c1, c2)].add(c3)
        leaf_items[(c1, c2, c3)].append(int(idx))

    # Order colliding items inside each leaf strictly by causal prior count (window < w), tie-break by item_idx
    for key, idxs in leaf_items.items():
        idxs.sort(key=lambda i: (-int(prior_counts[i]), i))

    return {
        "valid_c1": sorted(valid_c1),
        "valid_c2": {k: sorted(v) for k, v in valid_c2.items()},
        "valid_c3": {k: sorted(v) for k, v in valid_c3.items()},
        "leaf_items": dict(leaf_items),
    }


def trie_beam_search_batch(model: AutoregressiveSIDModel, hist_codes, hist_pad, trie, device, hist_bins=None, beam_size=BEAM_SIZE):
    """
    Batched Catalog-Aware Trie-Constrained Beam Search across 3 autoregressive steps.
    Returns list of top-K ranked item_idxs per query in batch.
    """
    B = hist_codes.shape[0]
    K = model.k_size
    h_emb = model.encode_history(hist_codes, hist_pad, hist_bins)
    bos_e = model.tok_emb(torch.full((B, 1), model.bos_tok, dtype=torch.long, device=device))

    # Step 1: logits over valid c1
    logp1 = F.log_softmax(model.decode_step(h_emb, hist_pad, [bos_e]), dim=-1)  # [B, K]
    mask1 = torch.full((K,), -1e9, device=device)
    mask1[trie["valid_c1"]] = 0.0
    logp1 = logp1 + mask1.unsqueeze(0)
    b1 = min(beam_size, len(trie["valid_c1"]))
    scores1, c1_top = torch.topk(logp1, k=b1, dim=-1)  # [B, b1]

    # Expand for Step 2: [B*b1, ...]
    h_emb_1 = h_emb.unsqueeze(1).expand(B, b1, -1, -1).reshape(B * b1, MAX_HIST, -1)
    pad_1 = hist_pad.unsqueeze(1).expand(B, b1, -1).reshape(B * b1, MAX_HIST)
    bos_1 = bos_e.unsqueeze(1).expand(B, b1, -1, -1).reshape(B * b1, 1, -1)
    c1_flat = c1_top.reshape(B * b1, 1)
    c1_e = model.tok_emb(c1_flat)

    logp2 = F.log_softmax(model.decode_step(h_emb_1, pad_1, [bos_1, c1_e]), dim=-1).view(B, b1, K)
    # Apply Trie c2 mask per (c1)
    c1_np = c1_top.cpu().numpy()
    mask2_np = np.full((B, b1, K), -1e9, dtype=np.float32)
    for bi in range(B):
        for ki in range(b1):
            v2 = trie["valid_c2"].get(int(c1_np[bi, ki]), [])
            if v2:
                mask2_np[bi, ki, v2] = 0.0
    tot2 = scores1.unsqueeze(-1) + logp2 + torch.from_numpy(mask2_np).to(device)  # [B, b1, K]
    tot2_flat = tot2.view(B, b1 * K)
    b2 = min(beam_size, b1 * K)
    scores2, idx2 = torch.topk(tot2_flat, k=b2, dim=-1)  # [B, b2]
    parent2 = idx2 // K
    c2_top = idx2 % K
    c1_beam2 = torch.gather(c1_top, 1, parent2)  # [B, b2]

    # Expand for Step 3: [B*b2, ...]
    h_emb_2 = h_emb.unsqueeze(1).expand(B, b2, -1, -1).reshape(B * b2, MAX_HIST, -1)
    pad_2 = hist_pad.unsqueeze(1).expand(B, b2, -1).reshape(B * b2, MAX_HIST)
    bos_2 = bos_e.unsqueeze(1).expand(B, b2, -1, -1).reshape(B * b2, 1, -1)
    c1_e2 = model.tok_emb(c1_beam2.reshape(B * b2, 1))
    c2_e2 = model.tok_emb(c2_top.reshape(B * b2, 1) + K)

    logp3 = F.log_softmax(model.decode_step(h_emb_2, pad_2, [bos_2, c1_e2, c2_e2]), dim=-1).view(B, b2, K)
    c1_b2_np = c1_beam2.cpu().numpy()
    c2_b2_np = c2_top.cpu().numpy()
    mask3_np = np.full((B, b2, K), -1e9, dtype=np.float32)
    for bi in range(B):
        for ki in range(b2):
            v3 = trie["valid_c3"].get((int(c1_b2_np[bi, ki]), int(c2_b2_np[bi, ki])), [])
            if v3:
                mask3_np[bi, ki, v3] = 0.0
    tot3 = scores2.unsqueeze(-1) + logp3 + torch.from_numpy(mask3_np).to(device)  # [B, b2, K]
    tot3_flat = tot3.view(B, b2 * K)
    b3 = min(beam_size, b2 * K)
    _, idx3 = torch.topk(tot3_flat, k=b3, dim=-1)
    parent3 = idx3 // K
    c3_top = idx3 % K
    c1_final = torch.gather(c1_beam2, 1, parent3).cpu().numpy()
    c2_final = torch.gather(c2_top, 1, parent3).cpu().numpy()
    c3_final = c3_top.cpu().numpy()

    # Unpack top-K unique items from winning SID leaves
    batch_item_preds = []
    batch_sid_preds = []
    for bi in range(B):
        ranked_items = []
        ranked_sids = []
        seen = set()
        for ki in range(b3):
            sid = (int(c1_final[bi, ki]), int(c2_final[bi, ki]), int(c3_final[bi, ki]))
            items_in_leaf = trie["leaf_items"].get(sid)
            if not items_in_leaf:
                continue
            if sid not in ranked_sids:
                ranked_sids.append(sid)
            for it in items_in_leaf:
                if it not in seen:
                    seen.add(it)
                    ranked_items.append(it)
                    if len(ranked_items) >= TOP_K:
                        break
            if len(ranked_items) >= TOP_K:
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


def train_and_eval_autoregressive_sid(
    model_name: str,
    train_samples,
    eval_samples,
    item_codes: np.ndarray,
    item_bins: np.ndarray,
    eligible_by_window: dict,
    prior_counts: dict,
    embs: np.ndarray,
    k_size: int,
    use_scale_bins: bool,
    device: torch.device,
    epochs: int = 20,
):
    set_seed(SEED)
    model = AutoregressiveSIDModel(k_size=k_size, use_scale_bins=use_scale_bins).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    hc_tr, hb_tr, hp_tr = prepare_sid_batch([s[0] for s in train_samples], item_codes, item_bins)
    tgt_tr = item_codes[[s[1] for s in train_samples]].astype(np.int64)

    hc_tr_t = torch.from_numpy(hc_tr).to(device)
    hb_tr_t = torch.from_numpy(hb_tr).to(device)
    hp_tr_t = torch.from_numpy(hp_tr).to(device)
    tgt_tr_t = torch.from_numpy(tgt_tr).to(device)

    bs = 256
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(hc_tr_t), device=device)
        for start in range(0, len(hc_tr_t), bs):
            idx = perm[start:start + bs]
            l1, l2, l3 = model.forward_train(
                hc_tr_t[idx], hp_tr_t[idx], tgt_tr_t[idx],
                hist_bins=hb_tr_t[idx] if use_scale_bins else None
            )
            loss = (
                F.cross_entropy(l1, tgt_tr_t[idx, 0])
                + F.cross_entropy(l2, tgt_tr_t[idx, 1])
                + F.cross_entropy(l3, tgt_tr_t[idx, 2])
            ) / 3.0
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()
    all_preds = {}
    all_sid_preds = {}
    latencies_ms = []
    with torch.no_grad():
        for w in range(5, 13):
            ex_list = eval_samples[w]
            if not ex_list:
                all_preds[w] = []
                all_sid_preds[w] = []
                continue
            trie = build_window_trie(eligible_by_window[w], item_codes, prior_counts[w])
            hc_ev, hb_ev, hp_ev = prepare_sid_batch([ex[0] for ex in ex_list], item_codes, item_bins)
            preds_w = []
            sids_w = []
            for start in range(0, len(hc_ev), 128):
                b_hc = torch.from_numpy(hc_ev[start:start + 128]).to(device)
                b_hb = torch.from_numpy(hb_ev[start:start + 128]).to(device) if use_scale_bins else None
                b_hp = torch.from_numpy(hp_ev[start:start + 128]).to(device)
                p_items, p_sids = trie_beam_search_batch(model, b_hc, b_hp, trie, device, hist_bins=b_hb)
                preds_w.extend(p_items)
                sids_w.extend(p_sids)
            all_preds[w] = preds_w
            all_sid_preds[w] = sids_w

        # Real single-query Trie Beam Search decode latency benchmark (100 queries at T_12)
        trie_12 = build_window_trie(eligible_by_window[12], item_codes, prior_counts[12])
        sample_ex = eval_samples[12][:100] if len(eval_samples[12]) >= 100 else eval_samples[5][:100]
        if sample_ex:
            hc_s, hb_s, hp_s = prepare_sid_batch([ex[0] for ex in sample_ex], item_codes, item_bins)
            for i in range(len(sample_ex)):
                b_hc = torch.from_numpy(hc_s[i:i + 1]).to(device)
                b_hb = torch.from_numpy(hb_s[i:i + 1]).to(device) if use_scale_bins else None
                b_hp = torch.from_numpy(hp_s[i:i + 1]).to(device)
                if device.type == "mps":
                    torch.mps.synchronize()
                t_s = time.perf_counter()
                _ = trie_beam_search_batch(model, b_hc, b_hp, trie_12, device, hist_bins=b_hb)
                if device.type == "mps":
                    torch.mps.synchronize()
                latencies_ms.append((time.perf_counter() - t_s) * 1000.0)

    return score_predictions(model_name, all_preds, eval_samples, (all_sid_preds, item_codes), embs, latencies_ms)


# ==============================================================================
# 3. MTP-Rank (Parallel 3-Head Multi-Token Prediction + Netflix L_rank)
# ==============================================================================
class MTPRankSIDModel(nn.Module):
    """
    Netflix arXiv:2610.15864 style Parallel Multi-Token Prediction (MTP) + Joint L_rank:
      - Single Transformer forward pass encodes user sequence -> h_u
      - 3 parallel factorized heads predict log-scores for (c1, c2, c3) simultaneously
      - Joint tuple score S(u, i) = s1(c1_i) + s2(c2_i) + s3(c3_i) is calibrated directly
        with sampled-softmax ranking loss L_rank over active training catalog items!
      - At serving time: 1 single forward pass + O(|C_w|) vectorized gather -> ~3x faster decode!
    """
    def __init__(self, k_size: int, d_model: int = D_MODEL):
        super().__init__()
        self.k_size = k_size
        self.tok_emb = nn.Embedding(3 * k_size + 1, d_model, padding_idx=3 * k_size)
        self.scale_emb = nn.Embedding(3 * 16 + 1, d_model, padding_idx=3 * 16)
        self.pos_emb = nn.Embedding(MAX_HIST, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=N_HEADS, dim_feedforward=d_model * 2,
            dropout=DROPOUT, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=N_LAYERS)
        self.norm = nn.LayerNorm(d_model)
        # Parallel 3-head MTP projections (1 pass!)
        self.head1 = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, k_size))
        self.head2 = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, k_size))
        self.head3 = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, k_size))

    def forward(self, hist_codes, hist_bins, hist_pad):
        B, H, _ = hist_codes.shape
        dev = hist_codes.device
        e = (
            self.tok_emb(hist_codes[:, :, 0])
            + self.tok_emb(hist_codes[:, :, 1] + self.k_size)
            + self.tok_emb(hist_codes[:, :, 2] + 2 * self.k_size)
            + 0.25 * (
                self.scale_emb(hist_bins[:, :, 0])
                + self.scale_emb(hist_bins[:, :, 1] + 16)
                + self.scale_emb(hist_bins[:, :, 2] + 32)
            )
        )
        e = e.masked_fill(hist_pad.unsqueeze(-1), 0.0)
        pos = torch.arange(H, device=dev).unsqueeze(0).expand(B, H)
        x = e + self.pos_emb(pos)
        causal_mask = torch.triu(torch.ones(H, H, device=dev, dtype=torch.bool), diagonal=1)
        out = self.norm(self.encoder(x, mask=causal_mask, src_key_padding_mask=hist_pad))
        h_u = out[:, -1, :]
        l1 = self.head1(h_u)
        l2 = self.head2(h_u)
        l3 = self.head3(h_u)
        return l1, l2, l3


def train_and_eval_mtp_rank(
    train_samples,
    eval_samples,
    item_codes: np.ndarray,
    item_bins: np.ndarray,
    items_df: pd.DataFrame,
    eligible_by_window: dict,
    prior_counts: dict,
    embs: np.ndarray,
    k_size: int,
    device: torch.device,
    epochs: int = 20,
):
    set_seed(SEED)
    model = MTPRankSIDModel(k_size=k_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    hc_tr, hb_tr, hp_tr = prepare_sid_batch([s[0] for s in train_samples], item_codes, item_bins)
    tgt_idx_tr = np.array([s[1] for s in train_samples], dtype=np.int64)
    tgt_codes_tr = item_codes[tgt_idx_tr].astype(np.int64)

    pre_item_idxs = items_df[items_df["first_seen_window"] <= 4]["item_idx"].to_numpy()
    # Deduplicate pre-cutoff unique SIDs for exact joint L_rank over all unique pre-cutoff SIDs!
    pre_sids = item_codes[pre_item_idxs]
    uniq_sid_tuples = sorted(set(map(tuple, pre_sids.tolist())))
    sid_to_uid = {t: i for i, t in enumerate(uniq_sid_tuples)}
    uniq_sids_t = torch.tensor(uniq_sid_tuples, dtype=torch.long, device=device)  # [U, 3]
    tgt_uid_tr = np.array([sid_to_uid[tuple(r)] for r in tgt_codes_tr.tolist()], dtype=np.int64)

    hc_tr_t = torch.from_numpy(hc_tr).to(device)
    hb_tr_t = torch.from_numpy(hb_tr).to(device)
    hp_tr_t = torch.from_numpy(hp_tr).to(device)
    tgt_c_t = torch.from_numpy(tgt_codes_tr).to(device)
    tgt_uid_t = torch.from_numpy(tgt_uid_tr).to(device)

    bs = 256
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(hc_tr_t), device=device)
        for start in range(0, len(hc_tr_t), bs):
            idx = perm[start:start + bs]
            l1, l2, l3 = model(hc_tr_t[idx], hb_tr_t[idx], hp_tr_t[idx])
            # Token-level MTP cross-entropy
            loss_mtp = (
                F.cross_entropy(l1, tgt_c_t[idx, 0])
                + F.cross_entropy(l2, tgt_c_t[idx, 1])
                + F.cross_entropy(l3, tgt_c_t[idx, 2])
            ) / 3.0
            # Netflix L_rank: joint listwise softmax across all unique pre-cutoff SIDs!
            joint_scores = (
                l1[:, uniq_sids_t[:, 0]]
                + l2[:, uniq_sids_t[:, 1]]
                + l3[:, uniq_sids_t[:, 2]]
            )  # [B, U]
            loss_rank = F.cross_entropy(joint_scores, tgt_uid_t[idx])
            loss = 0.5 * loss_mtp + 0.5 * loss_rank
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()
    all_preds = {}
    all_sid_preds = {}
    latencies_ms = []
    with torch.no_grad():
        for w in range(5, 13):
            ex_list = eval_samples[w]
            if not ex_list:
                all_preds[w] = []
                all_sid_preds[w] = []
                continue
            trie = build_window_trie(eligible_by_window[w], item_codes, prior_counts[w])
            w_sids = list(trie["leaf_items"].keys())
            w_sids_t = torch.tensor(w_sids, dtype=torch.long, device=device)  # [U_w, 3]
            hc_ev, hb_ev, hp_ev = prepare_sid_batch([ex[0] for ex in ex_list], item_codes, item_bins)

            preds_w = []
            sids_w = []
            for start in range(0, len(hc_ev), 256):
                b_hc = torch.from_numpy(hc_ev[start:start + 256]).to(device)
                b_hb = torch.from_numpy(hb_ev[start:start + 256]).to(device)
                b_hp = torch.from_numpy(hp_ev[start:start + 256]).to(device)
                l1, l2, l3 = model(b_hc, b_hb, b_hp)
                joint = l1[:, w_sids_t[:, 0]] + l2[:, w_sids_t[:, 1]] + l3[:, w_sids_t[:, 2]]
                top_u = torch.topk(joint, k=min(BEAM_SIZE, len(w_sids)), dim=-1).indices.cpu().numpy()
                for row in top_u:
                    ranked_items = []
                    ranked_sids = []
                    seen = set()
                    for ui in row:
                        sid = w_sids[int(ui)]
                        ranked_sids.append(sid)
                        for it in trie["leaf_items"][sid]:
                            if it not in seen:
                                seen.add(it)
                                ranked_items.append(it)
                                if len(ranked_items) >= TOP_K:
                                    break
                        if len(ranked_items) >= TOP_K:
                            break
                    preds_w.append(ranked_items[:TOP_K])
                    sids_w.append(ranked_sids[:TOP_K])
            all_preds[w] = preds_w
            all_sid_preds[w] = sids_w

        # Real single-query 1-pass decode latency benchmark (100 queries at T_12)
        trie_12 = build_window_trie(eligible_by_window[12], item_codes, prior_counts[12])
        w12_sids = list(trie_12["leaf_items"].keys())
        w12_sids_t = torch.tensor(w12_sids, dtype=torch.long, device=device)
        sample_ex = eval_samples[12][:100] if len(eval_samples[12]) >= 100 else eval_samples[5][:100]
        if sample_ex:
            hc_s, hb_s, hp_s = prepare_sid_batch([ex[0] for ex in sample_ex], item_codes, item_bins)
            for i in range(len(sample_ex)):
                b_hc = torch.from_numpy(hc_s[i:i + 1]).to(device)
                b_hb = torch.from_numpy(hb_s[i:i + 1]).to(device)
                b_hp = torch.from_numpy(hp_s[i:i + 1]).to(device)
                if device.type == "mps":
                    torch.mps.synchronize()
                t_s = time.perf_counter()
                l1, l2, l3 = model(b_hc, b_hb, b_hp)
                joint = l1[:, w12_sids_t[:, 0]] + l2[:, w12_sids_t[:, 1]] + l3[:, w12_sids_t[:, 2]]
                _ = torch.topk(joint, k=min(TOP_K, len(w12_sids)), dim=-1).indices
                if device.type == "mps":
                    torch.mps.synchronize()
                latencies_ms.append((time.perf_counter() - t_s) * 1000.0)

    return score_predictions("MTP-Rank", all_preds, eval_samples, (all_sid_preds, item_codes), embs, latencies_ms)


# ==============================================================================
# Unified Stratified Evaluator (Overall, Head-Repeat, Torso, Recent-Warm, Day-0 Cold, ILD, Latency)
# ==============================================================================
def compute_ild(item_list, embs: np.ndarray) -> float:
    if len(item_list) < 2:
        return 0.0
    vecs = embs[item_list]  # already L2-normalized
    sim = vecs @ vecs.T
    k = len(item_list)
    upper = sim[np.triu_indices(k, k=1)]
    return float(np.mean(1.0 - upper))


def score_predictions(model_name, all_preds, eval_samples, sid_bundle, embs: np.ndarray, latencies_ms):
    cohorts = ["overall", "head_repeat", "torso", "recent_warm", "day0_cold"]
    acc = {c: {"ndcg": [], "recall": [], "leaf_hit": []} for c in cohorts}
    by_window = {}
    ild_vals = []

    sid_preds_map, item_codes = sid_bundle if sid_bundle is not None else (None, None)

    for w in range(5, 13):
        ex_list = eval_samples[w]
        p_list = all_preds[w]
        w_ndcg, w_rec, w_cold_rec = [], [], []

        for qi, (ex, preds) in enumerate(zip(ex_list, p_list)):
            _, tgt_item, cohort = ex
            hit = 0.0
            ndcg = 0.0
            if tgt_item in preds:
                rank = preds.index(tgt_item) + 1
                hit = 1.0
                ndcg = 1.0 / math.log2(rank + 1)

            leaf_hit = hit
            if sid_preds_map is not None:
                tgt_sid = tuple(int(v) for v in item_codes[tgt_item])
                leaf_hit = 1.0 if tgt_sid in sid_preds_map[w][qi] else 0.0

            acc["overall"]["ndcg"].append(ndcg)
            acc["overall"]["recall"].append(hit)
            acc["overall"]["leaf_hit"].append(leaf_hit)
            if cohort in acc:
                acc[cohort]["ndcg"].append(ndcg)
                acc[cohort]["recall"].append(hit)
                acc[cohort]["leaf_hit"].append(leaf_hit)

            w_ndcg.append(ndcg)
            w_rec.append(hit)
            if cohort == "day0_cold":
                w_cold_rec.append(hit)
            if qi % 4 == 0:
                ild_vals.append(compute_ild(preds[:TOP_K], embs))

        by_window[str(w)] = {
            "n_queries": len(ex_list),
            "ndcg10": round(float(np.mean(w_ndcg)) if w_ndcg else 0.0, 4),
            "recall10": round(float(np.mean(w_rec)) if w_rec else 0.0, 4),
            "day0_cold_recall10": round(float(np.mean(w_cold_rec)) if w_cold_rec else 0.0, 4),
        }

    metrics = {
        "model": model_name,
        "n_eval_queries": len(acc["overall"]["ndcg"]),
        "ild10": round(float(np.mean(ild_vals)) if ild_vals else 0.0, 4),
        "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0, 3),
        "latency_p99_ms": round(float(np.percentile(latencies_ms, 99)) if latencies_ms else 0.0, 3),
        "cohorts": {},
        "by_window": by_window,
    }
    for c in cohorts:
        n_c = len(acc[c]["ndcg"])
        metrics["cohorts"][c] = {
            "n": n_c,
            "ndcg10": round(float(np.mean(acc[c]["ndcg"])) if n_c else 0.0, 4),
            "recall10": round(float(np.mean(acc[c]["recall"])) if n_c else 0.0, 4),
            "leaf_hit10": round(float(np.mean(acc[c]["leaf_hit"])) if n_c else 0.0, 4),
        }
    return metrics


def main():
    t0 = time.time()
    set_seed(SEED)
    device = get_device()
    print(f"Phase 3 running on device={device}")

    all_domain_results = {}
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

        train_samples, eval_samples = build_causal_sequences(inter_df)
        prior_counts = build_causal_prior_counts(inter_df, len(items_df))
        n_eval_tot = sum(len(v) for v in eval_samples.values())
        print(f"\n=== [{domain}] Train prefixes (T1..T4): {len(train_samples)} | Eval queries (T5..T12): {n_eval_tot} | K={k_size} ===")

        def load_sids(method_name):
            df = pd.read_parquet(os.path.join(d_dir, f"sids_{method_name}_frozenT4.parquet"))
            df = df.sort_values("item_idx").reset_index(drop=True)
            return df[["c1", "c2", "c3"]].to_numpy(dtype=np.int32), df[["b1", "b2", "b3"]].to_numpy(dtype=np.int32)

        c_rq, b_rq = load_sids("rq_vae")
        c_srq, b_srq = load_sids("srq_vae")
        c_hyb, b_hyb = load_sids("hybrid_sid")

        domain_models = {}
        # 1. SASRec
        domain_models["SASRec"] = train_and_eval_sasrec(train_samples, eval_samples, items_df, embs, device)
        # 2. TIGER-RQ
        domain_models["TIGER-RQ"] = train_and_eval_autoregressive_sid(
            "TIGER-RQ", train_samples, eval_samples, c_rq, b_rq, eligible_by_window, prior_counts, embs, k_size, False, device
        )
        # 3. SIGER-SRQ
        domain_models["SIGER-SRQ"] = train_and_eval_autoregressive_sid(
            "SIGER-SRQ", train_samples, eval_samples, c_srq, b_srq, eligible_by_window, prior_counts, embs, k_size, True, device
        )
        # 4. MTP-Rank (Netflix L_rank on SRQ-VAE)
        domain_models["MTP-Rank"] = train_and_eval_mtp_rank(
            train_samples, eval_samples, c_srq, b_srq, items_df, eligible_by_window, prior_counts, embs, k_size, device
        )
        # 5. Hybrid-CollabSID
        domain_models["Hybrid-CollabSID"] = train_and_eval_autoregressive_sid(
            "Hybrid-CollabSID", train_samples, eval_samples, c_hyb, b_hyb, eligible_by_window, prior_counts, embs, k_size, True, device
        )

        with open(os.path.join(d_dir, "recommender_eval_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(domain_models, f, indent=2)
        all_domain_results[domain] = domain_models

        print(f"  Results [{domain}]:")
        print(f"    {'Model':18s} | {'Overall N@10':12s} | {'Head N@10':10s} | {'Warm N@10':10s} | {'Day0 R@10':10s} | {'Day0 Leaf':10s} | {'ILD@10':7s} | {'P99 ms':7s}")
        for mn, r in domain_models.items():
            co = r["cohorts"]
            print(
                f"    {mn:18s} | {co['overall']['ndcg10']:12.4f} | {co['head_repeat']['ndcg10']:10.4f} | "
                f"{co['recent_warm']['ndcg10']:10.4f} | {co['day0_cold']['recall10']:10.4f} | "
                f"{co['day0_cold']['leaf_hit10']:10.4f} | {r['ild10']:7.4f} | {r['latency_p99_ms']:7.2f}"
            )

    with open(os.path.join(RESULTS_ROOT, "phase3_recommender_eval_all.json"), "w", encoding="utf-8") as f:
        json.dump(all_domain_results, f, indent=2)
    print(f"\n=== PHASE 3 COMPLETE in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
