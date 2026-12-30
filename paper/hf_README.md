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
  - arxiv:2612.42339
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
  - config_name: fashion_sids_rq_kmeans_frozenT4
    data_files:
      - split: train
        path: data/fashion/sids_rq_kmeans_frozenT4.parquet
  - config_name: fashion_sids_rq_kmeans_refitT8
    data_files:
      - split: train
        path: data/fashion/sids_rq_kmeans_refitT8.parquet
  - config_name: fashion_sids_rq_vae_frozenT4
    data_files:
      - split: train
        path: data/fashion/sids_rq_vae_frozenT4.parquet
  - config_name: fashion_sids_rq_vae_refitT8
    data_files:
      - split: train
        path: data/fashion/sids_rq_vae_refitT8.parquet
  - config_name: fashion_sids_srq_vae_frozenT4
    data_files:
      - split: train
        path: data/fashion/sids_srq_vae_frozenT4.parquet
  - config_name: fashion_sids_srq_vae_refitT8
    data_files:
      - split: train
        path: data/fashion/sids_srq_vae_refitT8.parquet
  - config_name: fashion_sids_hybrid_sid_frozenT4
    data_files:
      - split: train
        path: data/fashion/sids_hybrid_sid_frozenT4.parquet
  - config_name: fashion_sids_hybrid_sid_refitT8
    data_files:
      - split: train
        path: data/fashion/sids_hybrid_sid_refitT8.parquet
  - config_name: media_interactions
    data_files:
      - split: train
        path: data/media/interactions.parquet
  - config_name: media_items
    data_files:
      - split: train
        path: data/media/items.parquet
  - config_name: media_sids_rq_kmeans_frozenT4
    data_files:
      - split: train
        path: data/media/sids_rq_kmeans_frozenT4.parquet
  - config_name: media_sids_rq_kmeans_refitT8
    data_files:
      - split: train
        path: data/media/sids_rq_kmeans_refitT8.parquet
  - config_name: media_sids_rq_vae_frozenT4
    data_files:
      - split: train
        path: data/media/sids_rq_vae_frozenT4.parquet
  - config_name: media_sids_rq_vae_refitT8
    data_files:
      - split: train
        path: data/media/sids_rq_vae_refitT8.parquet
  - config_name: media_sids_srq_vae_frozenT4
    data_files:
      - split: train
        path: data/media/sids_srq_vae_frozenT4.parquet
  - config_name: media_sids_srq_vae_refitT8
    data_files:
      - split: train
        path: data/media/sids_srq_vae_refitT8.parquet
  - config_name: media_sids_hybrid_sid_frozenT4
    data_files:
      - split: train
        path: data/media/sids_hybrid_sid_frozenT4.parquet
  - config_name: media_sids_hybrid_sid_refitT8
    data_files:
      - split: train
        path: data/media/sids_hybrid_sid_refitT8.parquet
  - config_name: knowledge_interactions
    data_files:
      - split: train
        path: data/knowledge/interactions.parquet
  - config_name: knowledge_items
    data_files:
      - split: train
        path: data/knowledge/items.parquet
  - config_name: knowledge_sids_rq_kmeans_frozenT4
    data_files:
      - split: train
        path: data/knowledge/sids_rq_kmeans_frozenT4.parquet
  - config_name: knowledge_sids_rq_kmeans_refitT8
    data_files:
      - split: train
        path: data/knowledge/sids_rq_kmeans_refitT8.parquet
  - config_name: knowledge_sids_rq_vae_frozenT4
    data_files:
      - split: train
        path: data/knowledge/sids_rq_vae_frozenT4.parquet
  - config_name: knowledge_sids_rq_vae_refitT8
    data_files:
      - split: train
        path: data/knowledge/sids_rq_vae_refitT8.parquet
  - config_name: knowledge_sids_srq_vae_frozenT4
    data_files:
      - split: train
        path: data/knowledge/sids_srq_vae_frozenT4.parquet
  - config_name: knowledge_sids_srq_vae_refitT8
    data_files:
      - split: train
        path: data/knowledge/sids_srq_vae_refitT8.parquet
  - config_name: knowledge_sids_hybrid_sid_frozenT4
    data_files:
      - split: train
        path: data/knowledge/sids_hybrid_sid_frozenT4.parquet
  - config_name: knowledge_sids_hybrid_sid_refitT8
    data_files:
      - split: train
        path: data/knowledge/sids_hybrid_sid_refitT8.parquet
---
# DriftSID-Bench: Longitudinal Benchmark for Semantic-ID Codebook Drift & Generative Recommendation

[![arXiv](https://img.shields.io/badge/arXiv-2612.42339-b31b1b.svg)](https://arxiv.org/abs/2612.42339)

**arXiv Paper:** [arXiv:2612.42339](https://arxiv.org/abs/2612.42339) ([PDF](https://arxiv.org/pdf/2612.42339)) · **Benchmark Hub:** [rishabhmisra.github.io/datasets/driftsid-bench](https://rishabhmisra.github.io/datasets/driftsid-bench/) · **Interactive 3D Lab:** [semantic-id-explainer](https://rishabhmisra.github.io/labs/semantic-id-explainer/) · **Hugging Face:** [rishabhmisra/driftsid-bench](https://huggingface.co/datasets/rishabhmisra/driftsid-bench) · **Kaggle:** [rmisra/driftsid-bench](https://www.kaggle.com/datasets/rmisra/driftsid-bench) · **Croissant 1.0:** [croissant.json](https://huggingface.co/datasets/rishabhmisra/driftsid-bench/resolve/main/croissant.json) · **Newsletter:** [Sculpting Intelligence by Afterdays](https://byafterdays.substack.com)

**DriftSID-Bench** is an open-source, strictly causal 12-window longitudinal benchmark (396,166 chronological interactions, 22,993 users, 12,259 catalog items, 57.3% post-cutoff catalog arrival, and 83,304 Day-0 cold-start evaluation events) built to measure three production failure modes hidden by static leave-last-one-out RecSys splits:

1. **Semantic-ID codebook collision drift (T4 → T12):** Published generative recommender evaluations fit an RQ-VAE codebook across 100% of the multi-year catalog prior to interaction splitting, leaking future item distributions. DriftSID-Bench freezes tokenizers strictly at chronological window `T4` (with periodic `T8` refit checkpoints) and tracks out-of-distribution reconstruction MSE, inter-level residual coupling `|cos(e_l, r_l+1)|`, and cumulative Semantic-ID leaf collisions across `T5..T12`.
2. **Codebook-mutation breakage vs. lifecycle refresh:** Refitting a Semantic-ID codebook at `T8` mutates >99% of exact 3-level item tuples, collapsing downstream recall unless the sequential recommender is jointly retrained. DriftSID-Bench isolates codebook staleness from recommender weight staleness.
3. **The head-memorization, Day-0 cold-start, and decode-latency trade-off:** Benchmarks atomic IDs (`SASRec`), continuous semantic retrieval (`Dense-SASRec`), 3-step GPU Trie Beam Search (`TIGER-RQ`, `SIGER-SRQ`, `Hybrid-CollabSID`), and 1-pass parallel Multi-Token Prediction calibrated with joint listwise ranking loss (`MTP-Rank`) across 3 seeds and paired bootstrap confidence intervals.

## Quickstart

```python
from datasets import load_dataset

inter = load_dataset('rishabhmisra/driftsid-bench', 'fashion_interactions', split='train')
items = load_dataset('rishabhmisra/driftsid-bench', 'fashion_items', split='train')
sids  = load_dataset('rishabhmisra/driftsid-bench', 'fashion_sids_srq_vae_frozenT4', split='train')
print(len(inter), len(items), sids[0])
```

Reproduce embeddings, tokenizers, 3-seed recommender benchmarks, vector plots, and paper PDF locally:

```bash
git clone https://github.com/rishabhmisra/DriftSID-Bench.git
cd DriftSID-Bench
pip install -e '.[train,embeddings,plots]'

# Pre-built zero-leakage splits ship in data/; re-run from raw corpora via:
# python3 scripts/phase1_build_splits.py --raw-dir /path/to/raw_data
python3 scripts/phase2_embeddings_and_tokenizers.py
python3 scripts/phase3_train_and_eval_recommenders.py
python3 scripts/phase4_generate_plots_and_croissant.py
python3 scripts/phase5_generate_readme_and_paper.py
```

![Semantic-ID codebook collision drift across 12 chronological windows](https://huggingface.co/datasets/rishabhmisra/driftsid-bench/resolve/main/figures/fig1_codebook_drift.png)

## 1. Longitudinal Corpus Overview (100% Permissive CC BY 4.0 / CC0-1.0)

Every domain enforces timestamp-atomic 12-window splits (`max(ts in T_k) < min(ts in T_k+1)`), launch-day item descriptions free of future reviews or active-user target leakage, and strict past history (`tau < t`) in both training and evaluation:

| Domain | Source (license) | Span | Users | Items (post-T4 churn) | Interactions | Day-0 cold eval |
|---|---|---|---:|---:|---:|---:|
| `fashion` | RentTheRunway (CC BY 4.0) | 2011-2018 | 5,591 | 5,498 (65.1%) | 50,314 | 7,508 |
| `media` | IMDb releases (CC BY 4.0) | 1998-2018 | 14,022 | 1,570 (36.2%) | 254,424 | 67,426 |
| `knowledge` | OpenAlex AI (CC0-1.0) | 2019-2026 | 3,380 | 5,191 (55.4%) | 91,428 | 8,370 |
| **Total** | **3 longitudinal domains** | **1998-2026** | **22,993** | **12,259 (57.3%)** | **396,166** | **83,304** |

- **`fashion` (category expansion):** Pre-cutoff inventory (`T1-T4`) centers on formal event rentals (`dress`, `gown`, `sheath`), whereas `T9-T12` captures everyday workwear subscription inventory (`top`, `sweater`), driving 65.1% post-cutoff catalog turnover.
- **`media` (release waves):** Two decades of cinema shifting from comedy-led back-catalog mixes toward franchise action/sci-fi releases (36.2% post-cutoff catalog arrival).
- **`knowledge` (AI research topic shift, 2019-2026):** Pre-cutoff works (2019-2021) focus on domain adaptation, privacy-preserving ML, and GNNs, while `T9-T12` (2024-2026) shifts into LLM reasoning, robotics RL, and AI safety (`cited_pub_date < citing_pub_date` enforced).

## 2. Tokenizer Codebook Drift (T4 → T12)

Codebook sizes `K ∈ {16, 24}` with `L = 3` levels match industrial `N / K³ ≈ 0.38 - 0.40` catalog load factors under identical causal pre-cutoff centering:

| Domain | Tokenizer | T4 coll. | T12 frozen | Drift (Δ pp) | T12 refit T8 | &#124;cos(e<sub>l</sub>, r<sub>l+1</sub>)&#124; | OOD MSE |
|---|---|---:|---:|---:|---:|---:|---:|
| `fashion` (K=24) | RQ-KMeans | 68.47% | 82.99% | **+14.52** | 83.25% | 0.1332 | **1.02x** |
| `fashion` | RQ-VAE (λ=1) | 51.69% | 69.41% | +17.72 | 70.63% | 0.1809 | 1.10x |
| `fashion` | SRQ-VAE (SIGER) | 49.04% | **66.02%** | +16.98 | 66.99% | **0.0940** | 1.14x |
| `fashion` | Hybrid-CollabSID | **30.90%** | 67.64% | +36.74 | **58.38%** | N/A | N/A |
| `media` (K=16) | RQ-KMeans | 23.38% | 32.17% | +8.79 | 27.52% | 0.0721 | **1.19x** |
| `media` | RQ-VAE (λ=1) | 18.38% | 25.99% | **+7.61** | 24.01% | 0.0834 | 1.29x |
| `media` | SRQ-VAE (SIGER) | **14.49%** | **22.10%** | **+7.61** | **21.72%** | **0.0125** | 1.32x |
| `media` | Hybrid-CollabSID | 18.68% | 33.38% | +14.70 | 27.90% | N/A | N/A |
| `knowledge` (K=24) | RQ-KMeans | 34.01% | 52.03% | +18.02 | 51.84% | 0.0888 | **1.23x** |
| `knowledge` | RQ-VAE (λ=1) | 26.40% | 41.03% | **+14.63** | 38.55% | 0.0847 | 1.34x |
| `knowledge` | SRQ-VAE (SIGER) | **22.64%** | **38.64%** | +16.00 | **36.14%** | **0.0127** | 1.39x |
| `knowledge` | Hybrid-CollabSID | 44.43% | 63.59% | +19.16 | 58.31% | N/A | N/A |

## 3. Sequential Recommenders Across Causal Windows T5..T12 (3-Seed Mean ± Std, ×100)

All models use matched 2-layer causal Transformers (`d_model = 128`, `4` heads, history length `16`) trained on strict-past `T1..T4` prefixes and evaluated on full `T5..T12` test splits (24K stratified queries on `media`) over 3 seeds (`42, 43, 44`). Metrics are scaled `×100`:

| Domain | Model | All N@10 | Head N@10 | Warm N@10 | Day-0 R@10 | Day-0 leaf | P99 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `fashion` | SASRec | 0.15 ± 0.02 | 1.84 | 0.00 | 0.00 ± 0.00 | 0.00 | 4.34 |
| `fashion` | Dense-SASRec | **0.28 ± 0.03** | 1.44 | **0.18** | **0.60 ± 0.11** | 0.60 | **2.67** |
| `fashion` | TIGER-RQ | 0.22 ± 0.01 | **3.06** | 0.01 | 0.02 ± 0.02 | **23.06** | 7.09 |
| `fashion` | SIGER-SRQ | 0.20 ± 0.02 | 2.75 | 0.01 | 0.01 ± 0.01 | 22.47 | 7.00 |
| `fashion` | MTP-Rank | 0.19 ± 0.01 | 1.50 | 0.05 | 0.08 ± 0.01 | 11.04 | 3.12 |
| `fashion` | Hybrid-CollabSID | 0.27 ± 0.02 | 2.06 | 0.05 | 0.09 ± 0.03 | 4.63 | 7.04 |
| `media` | SASRec | 0.63 ± 0.02 | **3.52** | 0.00 | 0.00 ± 0.00 | 0.00 | 4.45 |
| `media` | Dense-SASRec | **1.20 ± 0.04** | 2.77 | **1.36** | **2.95 ± 0.17** | **2.95** | 3.75 |
| `media` | TIGER-RQ | 0.57 ± 0.01 | 3.06 | 0.12 | 0.52 ± 0.06 | 1.09 | 7.00 |
| `media` | SIGER-SRQ | 0.50 ± 0.05 | 3.01 | 0.14 | 0.40 ± 0.04 | 0.94 | 4.73 |
| `media` | MTP-Rank | 0.61 ± 0.04 | 1.23 | 0.46 | 1.23 ± 0.11 | 1.80 | **2.98** |
| `media` | Hybrid-CollabSID | 0.61 ± 0.01 | 2.00 | 0.28 | 0.45 ± 0.10 | 1.87 | 6.70 |
| `knowledge` | SASRec | 1.04 ± 0.04 | **5.06** | 0.00 | 0.00 ± 0.00 | 0.00 | 4.45 |
| `knowledge` | Dense-SASRec | **1.18 ± 0.06** | 3.86 | **0.43** | **1.74 ± 0.03** | 1.74 | **3.78** |
| `knowledge` | TIGER-RQ | 1.05 ± 0.03 | 3.69 | 0.23 | 0.78 ± 0.12 | 1.85 | 5.21 |
| `knowledge` | SIGER-SRQ | 1.09 ± 0.04 | 4.31 | 0.11 | 0.50 ± 0.08 | 1.11 | 4.74 |
| `knowledge` | MTP-Rank | 0.52 ± 0.01 | 0.81 | 0.30 | 0.92 ± 0.17 | 1.84 | 3.98 |
| `knowledge` | Hybrid-CollabSID | 1.00 ± 0.05 | 3.07 | 0.26 | 0.56 ± 0.19 | **6.87** | 4.53 |

![Head-repeat memorization vs Day-0 cold-start Pareto frontier](https://huggingface.co/datasets/rishabhmisra/driftsid-bench/resolve/main/figures/fig2_head_vs_cold_pareto.png)

## 4. Downstream T8 Codebook-Mutation vs. Joint Lifecycle Refresh (T9..T12 Overall NDCG@10 ×100)

| Domain | Model | Frozen T4 code + frozen model | Refit T8 code + frozen model (mutation) | Frozen T4 code + retrain T8 | Refit T8 code + retrain T8 |
|---|---|---:|---:|---:|---:|
| `fashion` | SIGER-SRQ | 0.11 | 0.07 | 0.12 | **0.16** |
| `fashion` | Hybrid-CollabSID | 0.14 | 0.08 | 0.19 | **0.20** |
| `media` | SIGER-SRQ | 0.45 | 0.26 | 0.78 | **0.81** |
| `media` | Hybrid-CollabSID | 0.47 | 0.42 | 0.75 | **0.96** |
| `knowledge` | SIGER-SRQ | 0.70 | 0.22 | 1.01 | **1.04** |
| `knowledge` | Hybrid-CollabSID | 0.77 | 0.06 | 0.78 | **0.88** |

![Residual coupling, T8 codebook mutation, and P99 decode latency](https://huggingface.co/datasets/rishabhmisra/driftsid-bench/resolve/main/figures/fig3_orthogonality_and_latency.png)

## 5. Limitations, Licensing & Citation

- **Scope & limitations:** Catalog scales (`1.6K-5.5K` items/domain) pair proportionally with codebooks `K ∈ {16, 24}` (`N / K³ ≈ 0.39`) for fast single-GPU reproducibility rather than billion-parameter LLM checkpoints. OpenAlex quarterly sampling sorts by cumulative citations (introducing citation survivorship bias in earlier windows), and all user IDs are pseudonymized keys with zero PII.
- **License:** Code and evaluation harness under **MIT**; curated splits, precomputed `BAAI/bge-small-en-v1.5` embeddings, and reference SIDs under **CC BY 4.0** (upstream: RentTheRunway `CC BY 4.0`, IMDb academic release `CC BY 4.0`, OpenAlex `CC0-1.0`).

```bibtex
@article{misra2026driftsidbench,
  title={DriftSID-Bench: Measuring Semantic-ID Codebook Drift, Head-vs-Cold Trade-Offs,
         and Serving Physics in Generative Recommendation},
  author={Misra, Rishabh},
  journal={arXiv preprint arXiv:2612.42339},
  year={2026},
  eprint={2612.42339},
  archivePrefix={arXiv},
  primaryClass={cs.IR},
  doi={10.48550/arXiv.2612.42339},
  url={https://arxiv.org/abs/2612.42339}
}
```
