---
pretty_name: DriftSID-Bench (Longitudinal Semantic-ID & Generative Recommendation Benchmark)
license: cc-by-4.0
language:
  - en
task_categories:
  - tabular-classification
  - feature-extraction
  - text-ranking
  - text-retrieval
tags:
  - recommender-systems
  - generative-recommendation
  - semantic-id
  - rq-vae
  - cold-start
  - temporal-drift
  - croissant
size_categories:
  - 100K<n<1M
configs:
  - config_name: fashion_interactions
    data_files:
      - split: train
        path: data/fashion/interactions.parquet
  - config_name: fashion_items
    data_files:
      - split: train
        path: data/fashion/items.parquet
  - config_name: fashion_sids_srq_vae
    data_files:
      - split: train
        path: data/fashion/sids_srq_vae_frozenT4.parquet
  - config_name: fashion_sids_rq_vae
    data_files:
      - split: train
        path: data/fashion/sids_rq_vae_frozenT4.parquet
  - config_name: fashion_sids_hybrid
    data_files:
      - split: train
        path: data/fashion/sids_hybrid_sid_frozenT4.parquet
  - config_name: media_interactions
    data_files:
      - split: train
        path: data/media/interactions.parquet
  - config_name: media_items
    data_files:
      - split: train
        path: data/media/items.parquet
  - config_name: media_sids_srq_vae
    data_files:
      - split: train
        path: data/media/sids_srq_vae_frozenT4.parquet
  - config_name: media_sids_rq_vae
    data_files:
      - split: train
        path: data/media/sids_rq_vae_frozenT4.parquet
  - config_name: media_sids_hybrid
    data_files:
      - split: train
        path: data/media/sids_hybrid_sid_frozenT4.parquet
  - config_name: knowledge_interactions
    data_files:
      - split: train
        path: data/knowledge/interactions.parquet
  - config_name: knowledge_items
    data_files:
      - split: train
        path: data/knowledge/items.parquet
  - config_name: knowledge_sids_srq_vae
    data_files:
      - split: train
        path: data/knowledge/sids_srq_vae_frozenT4.parquet
  - config_name: knowledge_sids_rq_vae
    data_files:
      - split: train
        path: data/knowledge/sids_rq_vae_frozenT4.parquet
  - config_name: knowledge_sids_hybrid
    data_files:
      - split: train
        path: data/knowledge/sids_hybrid_sid_frozenT4.parquet
---
# DriftSID-Bench: Longitudinal Benchmark for Semantic-ID Codebook Drift & Generative Recommendation

** Benchmark Hub:** [rishabhmisra.github.io/datasets/driftsid-bench](https://rishabhmisra.github.io/datasets/driftsid-bench/) · ** Hugging Face:** [rishabhmisra/driftsid-bench](https://huggingface.co/datasets/rishabhmisra/driftsid-bench) · ** Paper (PDF):** [paper/driftsid_bench.pdf](paper/driftsid_bench.pdf) · ** Croissant 1.0:** [croissant.json](croissant.json) · ** Newsletter:** [AI Systems at Scale](https://aisystemsatscale.substack.com)

**DriftSID-Bench** is an open-source, strictly causal 12-window longitudinal benchmark (**400,168 interactions**, **23,019 users**, **12,312 catalog items**, **57.3% post-cutoff catalog arrival**, and **82,601 Day-0 cold-start evaluation events**) designed to diagnose three production failure modes invisible in static random/leave-last-one-out RecSys splits:

1. **Semantic-ID Codebook Collision Drift ($T_4 \to T_{12}$):** Standard generative recommender papers fit an RQ-VAE codebook across the *entire* 10-year item catalog before splitting interactions, leaking future item semantics. DriftSID-Bench freezes tokenizers strictly at chronological window $T_4$ (plus an optional periodic refit checkpoint at $T_8$) and tracks out-of-distribution reconstruction drift, residual coupling $|\cos(e_l, r_{l+1})|$, and cumulative Semantic-ID leaf collisions across $T_5 \dots T_{12}$.
2. **The Head-Memorization vs. Day-0 Cold-Start Pareto Frontier:** Evaluates every model across stratified item-lifecycle cohorts (`head_repeat`, `torso`, `recent_warm`, and zero-interaction `day0_cold`) under zero-leakage cumulative catalog prefix tries (`first_seen_window <= w`).
3. **Serving Decode Physics:** Benchmarks 3-step sequential Trie-Constrained Beam Search (`TIGER-RQ`, `SIGER-SRQ`, `Hybrid-CollabSID`) against 1-pass Parallel Multi-Token Prediction calibrated with joint listwise ranking loss (`MTP-Rank`).

![Semantic-ID Codebook Drift Trajectory](figures/fig1_codebook_drift.png)

## 1. Corpus Overview (100% Permissive CC BY 4.0 / CC0-1.0)

| Domain | Source & License | Time Span | Users | Total Items | Pre-Cutoff ($T_1..T_4$) | Post-Cutoff ($T_5..T_{12}$) | Interactions | Day-0 Cold Eval |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`fashion`** | RentTheRunway (`CC BY 4.0`) | `2011-09 to 2018-01` | 5,591 | 5,498 | 1,919 | 3,579 (65.1%) | 50,314 | 7,505 |
| **`media`** | IMDb Releases (`CC BY 4.0`) | `1998-07 to 2018-01` | 14,022 | 1,570 | 1,001 | 569 (36.2%) | 254,424 | 67,568 |
| **`knowledge`** | OpenAlex AI (`CC0-1.0`) | `2019-01 to 2026-12` | 3,406 | 5,244 | 2,337 | 2,907 (55.4%) | 95,430 | 7,528 |
| **Total** | **3 Longitudinal Domains** | **Up to Dec 2026** | **23,019** | **12,312** | **5,257** | **7,055 (57.3%)** | **400,168** | **82,601** |

### Real-World Structural Drift Regimes
- **`fashion` (Seasonal & Category Expansion):** Pre-cutoff inventory ($T_1..T_4$) is dominated by formal event rentals (`dress`, `gown`, `sheath`), whereas $T_9..T_{12}$ captures the workwear subscription expansion (`top`, `sweater`), forcing `65.1%` post-cutoff catalog turnover.
- **`media` (Franchise Release Waves):** Captures two decades of cinema shifting from comedy-led catalog mixes toward franchise action/sci-fi releases (`36.2%` post-cutoff catalog arrival; `67,568` Day-0 release reviews).
- **`knowledge` (AI Paradigm Shift, 2019-2026):** Pre-cutoff works ($2019..2021$) center on few-shot domain adaptation, privacy-preserving ML, and GNNs, while $T_9..T_{12}$ ($2024..2026$) shifts sharply into LLM reasoning, robotics RL, and AI safety/cybersecurity (`1.39x` OOD semantic reconstruction MSE increase).

## 2. Empirical Results: Tokenizer Codebook Drift ($T_4 \to T_{12}$)

Codebook sizes $K \in \{16, 24\}$ with $L=3$ levels match production $N / K^L \approx 0.38 - 0.40$ catalog load factors:

| Domain ($K, L=3$) | Tokenizer | $T_4$ Coll. (%) | $T_{12}$ Coll. (Frozen $T_4$) | Drift ($\Delta$ pp) | $T_{12}$ Coll. (Refit $T_8$) | Residual Coupling $|\cos(e_l, r_{l+1})|$ | OOD MSE Ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| `fashion` ($K=24$) | RQ-KMeans | 22.88% | 46.13% | +23.25 | 39.41% | 0.0776 | 1.14x |
| `fashion` ($K=24$) | RQ-VAE (lambda=1) | 13.44% | 32.90% | +19.46 | 32.23% | 0.0934 | 1.21x |
| `fashion` ($K=24$) | **SRQ-VAE (SIGER)** | 13.39% | 32.38% | +18.99 | 30.41% | 0.0116 | 1.22x |
| `fashion` ($K=24$) | Hybrid Collab-SID | 16.83% | 56.13% | +39.30 | 40.54% | 0.0116 | 1.22x |
| `media` ($K=16$) | RQ-KMeans | 22.38% | 31.46% | +9.08 | 28.54% | 0.0576 | 1.19x |
| `media` ($K=16$) | RQ-VAE (lambda=1) | 19.18% | 25.03% | +5.85 | 24.33% | 0.0827 | 1.30x |
| `media` ($K=16$) | **SRQ-VAE (SIGER)** | 14.79% | 20.96% | +6.17 | 20.13% | 0.0091 | 1.30x |
| `media` ($K=16$) | Hybrid Collab-SID | 21.88% | 35.29% | +13.41 | 27.26% | 0.0091 | 1.30x |
| `knowledge` ($K=24$) | RQ-KMeans | 35.34% | 54.12% | +18.78 | 48.74% | 0.0665 | 1.26x |
| `knowledge` ($K=24$) | RQ-VAE (lambda=1) | 25.67% | 38.84% | +13.17 | 37.76% | 0.0828 | 1.34x |
| `knowledge` ($K=24$) | **SRQ-VAE (SIGER)** | 22.38% | 37.41% | +15.03 | 36.19% | 0.0127 | 1.39x |
| `knowledge` ($K=24$) | Hybrid Collab-SID | 44.37% | 61.06% | +16.69 | 59.36% | 0.0127 | 1.39x |

![Residual Orthogonality and Decode Latency](figures/fig3_orthogonality_and_latency.png)

## 3. Empirical Results: 5 Sequential Recommenders ($T_5 \dots T_{12}$)

All five PyTorch baselines share matched hidden dimension (`d_model=128`, `2` Transformer layers, `4` heads) trained strictly on $T_1..T_4$ prefixes and evaluated on identical paired causal queries across $T_5..T_{12}$:

| Domain | Model | Overall NDCG@10 | Overall Recall@10 | Head-Repeat NDCG@10 | Recent-Warm NDCG@10 | Day-0 Cold Recall@10 | Day-0 LeafHit@10 | ILD@10 | P99 Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fashion` | **SASRec** | 0.0017 | 0.0040 | 0.0247 | 0.0000 | 0.0000 | 0.0000 | 0.2055 | 4.32 |
| `fashion` | **TIGER-RQ** | 0.0010 | 0.0025 | 0.0091 | 0.0002 | 0.0000 | 0.0011 | 0.1673 | 11.77 |
| `fashion` | **SIGER-SRQ** | 0.0025 | 0.0048 | 0.0232 | 0.0006 | 0.0022 | 0.0033 | 0.1711 | 7.46 |
| `fashion` | **MTP-Rank** | 0.0022 | 0.0053 | 0.0029 | 0.0011 | 0.0066 | 0.0066 | 0.1636 | 3.47 |
| `fashion` | **Hybrid-CollabSID** | 0.0022 | 0.0055 | 0.0153 | 0.0006 | 0.0044 | 0.0055 | 0.1671 | 7.50 |
| `media` | **SASRec** | 0.0077 | 0.0150 | 0.0432 | 0.0000 | 0.0000 | 0.0000 | 0.3938 | 1.24 |
| `media` | **TIGER-RQ** | 0.0064 | 0.0145 | 0.0384 | 0.0023 | 0.0056 | 0.0125 | 0.3383 | 9.56 |
| `media` | **SIGER-SRQ** | 0.0076 | 0.0145 | 0.0414 | 0.0027 | 0.0069 | 0.0075 | 0.3673 | 9.54 |
| `media` | **MTP-Rank** | 0.0071 | 0.0125 | 0.0064 | 0.0040 | 0.0094 | 0.0100 | 0.3529 | 1.35 |
| `media` | **Hybrid-CollabSID** | 0.0097 | 0.0228 | 0.0226 | 0.0056 | 0.0106 | 0.0138 | 0.3486 | 9.13 |
| `knowledge` | **SASRec** | 0.0064 | 0.0133 | 0.0191 | 0.0000 | 0.0000 | 0.0000 | 0.2935 | 2.09 |
| `knowledge` | **TIGER-RQ** | 0.0107 | 0.0205 | 0.0222 | 0.0000 | 0.0063 | 0.0084 | 0.2254 | 7.43 |
| `knowledge` | **SIGER-SRQ** | 0.0098 | 0.0213 | 0.0297 | 0.0019 | 0.0105 | 0.0105 | 0.2285 | 7.96 |
| `knowledge` | **MTP-Rank** | 0.0075 | 0.0160 | 0.0126 | 0.0023 | 0.0105 | 0.0168 | 0.2364 | 2.15 |
| `knowledge` | **Hybrid-CollabSID** | 0.0102 | 0.0208 | 0.0207 | 0.0042 | 0.0084 | 0.0147 | 0.2095 | 8.20 |

![Head vs Cold Pareto Frontier](figures/fig2_head_vs_cold_pareto.png)

## 4. Quickstart (Python & Hugging Face `datasets`)

### Load Directly via Hugging Face `datasets`
```python
from datasets import load_dataset

interactions = load_dataset('rishabhmisra/driftsid-bench', 'fashion_interactions', split='train')
items        = load_dataset('rishabhmisra/driftsid-bench', 'fashion_items', split='train')
sids         = load_dataset('rishabhmisra/driftsid-bench', 'fashion_sids_srq_vae', split='train')
print(len(interactions), len(items), sids[0])
```

### Reproduce All 3 Domains, 4 Tokenizers & 5 Recommenders Locally
```bash
git clone https://github.com/rishabhmisra/DriftSID-Bench.git
cd DriftSID-Bench
pip install -e '.[embeddings,plots]'

python3 scripts/phase2_embeddings_and_tokenizers.py
python3 scripts/phase3_train_and_eval_recommenders.py
python3 scripts/phase4_generate_plots_and_croissant.py
```

## 5. Citation & License

Code and evaluation scripts are licensed under **MIT**; curated dataset splits, embeddings, and reference Semantic IDs are licensed under **CC BY 4.0**.

```bibtex
@article{misra2026driftsidbench,
  title={DriftSID-Bench: Measuring Semantic-ID Codebook Drift, Head-vs-Cold Trade-Offs, and Serving Physics in Generative Recommendation},
  author={Misra, Rishabh},
  year={2026},
  url={https://rishabhmisra.github.io/datasets/driftsid-bench/}
}
```
