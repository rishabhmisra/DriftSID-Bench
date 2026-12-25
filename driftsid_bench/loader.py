"""Lightweight reference loader and causal evaluation utilities for DriftSID-Bench."""
import json
import math
import os
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

DOMAINS = ("fashion", "media", "knowledge")
DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def load_benchmark_summary(data_dir: str = DEFAULT_DATA_DIR) -> dict:
    with open(os.path.join(data_dir, "benchmark_summary.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def load_domain(
    domain: str,
    data_dir: str = DEFAULT_DATA_DIR,
    tokenizer: Optional[str] = "srq_vae",
    regime: str = "frozenT4",
) -> dict:
    """
    Load a single DriftSID-Bench domain bundle with strict zero-leakage artifacts.

    Args:
        domain: One of 'fashion', 'media', or 'knowledge'.
        data_dir: Path to DriftSID-Bench data directory.
        tokenizer: Optional reference SID table ('rq_kmeans', 'rq_vae', 'srq_vae', 'hybrid_sid', or None).
        regime: 'frozenT4' (tokenizer frozen after T_4) or 'refitT8' (periodic refit at T_8).

    Returns:
        Dictionary containing 'items', 'interactions', 'embeddings', 'eligible_catalogs',
        'stats', and (if requested) 'sids'.
    """
    if domain not in DOMAINS:
        raise ValueError(f"Unknown domain '{domain}'. Expected one of {DOMAINS}.")
    d_dir = os.path.join(data_dir, domain)
    bundle = {
        "domain": domain,
        "items": pd.read_parquet(os.path.join(d_dir, "items.parquet")),
        "interactions": pd.read_parquet(os.path.join(d_dir, "interactions.parquet")),
        "embeddings": np.load(os.path.join(d_dir, "embeddings_fp16.npy")),
    }
    with open(os.path.join(d_dir, "eligible_catalogs.json"), "r", encoding="utf-8") as f:
        bundle["eligible_catalogs"] = {int(r["window"]): r for r in json.load(f)}
    with open(os.path.join(d_dir, "stats.json"), "r", encoding="utf-8") as f:
        bundle["stats"] = json.load(f)
    if tokenizer is not None:
        sid_path = os.path.join(d_dir, f"sids_{tokenizer}_{regime}.parquet")
        if os.path.exists(sid_path):
            bundle["sids"] = pd.read_parquet(sid_path)
    return bundle


def build_window_trie(
    eligible_item_idxs: List[int],
    item_codes: np.ndarray,
    prior_counts: Optional[np.ndarray] = None,
) -> dict:
    """Construct a catalog-aware prefix trie over eligible items at window w."""
    valid_c1 = set()
    valid_c2 = defaultdict(set)
    valid_c3 = defaultdict(set)
    leaf_items = defaultdict(list)

    for idx in eligible_item_idxs:
        c1, c2, c3 = int(item_codes[idx, 0]), int(item_codes[idx, 1]), int(item_codes[idx, 2])
        valid_c1.add(c1)
        valid_c2[c1].add(c2)
        valid_c3[(c1, c2)].add(c3)
        leaf_items[(c1, c2, c3)].append(int(idx))

    if prior_counts is not None:
        for idxs in leaf_items.values():
            idxs.sort(key=lambda i: (-int(prior_counts[i]), i))

    return {
        "valid_c1": sorted(valid_c1),
        "valid_c2": {k: sorted(v) for k, v in valid_c2.items()},
        "valid_c3": {k: sorted(v) for k, v in valid_c3.items()},
        "leaf_items": dict(leaf_items),
    }


def evaluate_predictions(
    predictions: List[List[int]],
    targets: List[int],
    cohorts: List[str],
    top_k: int = 10,
) -> Dict[str, Dict[str, float]]:
    """Compute Overall + Cohort-Stratified NDCG@K and Recall@K."""
    buckets = defaultdict(lambda: {"ndcg": [], "recall": []})
    for preds, tgt, coh in zip(predictions, targets, cohorts):
        cut = preds[:top_k]
        hit = 1.0 if tgt in cut else 0.0
        ndcg = (1.0 / math.log2(cut.index(tgt) + 2)) if hit > 0 else 0.0
        for key in ("overall", coh):
            buckets[key]["ndcg"].append(ndcg)
            buckets[key]["recall"].append(hit)
    return {
        k: {
            "n": len(v["ndcg"]),
            "ndcg@k": round(float(np.mean(v["ndcg"])), 4),
            "recall@k": round(float(np.mean(v["recall"])), 4),
        }
        for k, v in buckets.items()
    }
