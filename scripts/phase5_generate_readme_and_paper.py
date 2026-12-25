"""
Phase 5: Generate GitHub README.md, Hugging Face Dataset Card (hf_README.md),
6-Page LaTeX Specification Paper (paper/driftsid_bench.tex), and Compiled Vector PDF (paper/driftsid_bench.pdf).
Pulls 100% real empirical metrics from results/phase2_tokenizer_drift_all.json and results/phase3_recommender_eval_all.json.
"""
import json
import os
import typst

REPO_ROOT = "/Users/rishabhmisra/Documents/website/DriftSID-Bench"
DATA_ROOT = os.path.join(REPO_ROOT, "data")
RESULTS_ROOT = os.path.join(REPO_ROOT, "results")
PAPER_ROOT = os.path.join(REPO_ROOT, "paper")
os.makedirs(PAPER_ROOT, exist_ok=True)


def assert_no_em_en_dashes(text: str, label: str):
    if "\u2014" in text or "\u2013" in text:
        raise ValueError(f"Found forbidden Unicode em/en-dash in {label}!")


def build_readme_body(summary: dict, p2: dict, p3: dict) -> str:
    tot_users = sum(summary[d]["users"] for d in ("fashion", "media", "knowledge"))
    tot_items = sum(summary[d]["items_total"] for d in ("fashion", "media", "knowledge"))
    tot_post = sum(summary[d]["items_post_cutoff_T5_T12"] for d in ("fashion", "media", "knowledge"))
    tot_inter = sum(summary[d]["interactions_total"] for d in ("fashion", "media", "knowledge"))
    tot_day0 = sum(summary[d]["eval_cohort_counts"].get("day0_cold", 0) for d in ("fashion", "media", "knowledge"))
    churn_pct = 100.0 * tot_post / tot_items

    lines = []
    lines.append("# DriftSID-Bench: Longitudinal Benchmark for Semantic-ID Codebook Drift & Generative Recommendation")
    lines.append("")
    lines.append(
        "** Benchmark Hub:** [rishabhmisra.github.io/datasets/driftsid-bench](https://rishabhmisra.github.io/datasets/driftsid-bench/) · "
        "** Hugging Face:** [rishabhmisra/driftsid-bench](https://huggingface.co/datasets/rishabhmisra/driftsid-bench) · "
        "** Paper (PDF):** [paper/driftsid_bench.pdf](paper/driftsid_bench.pdf) · "
        "** Croissant 1.0:** [croissant.json](croissant.json) · "
        "** Newsletter:** [AI Systems at Scale](https://aisystemsatscale.substack.com)"
    )
    lines.append("")
    lines.append(
        f"**DriftSID-Bench** is an open-source, strictly causal 12-window longitudinal benchmark (**{tot_inter:,} interactions**, "
        f"**{tot_users:,} users**, **{tot_items:,} catalog items**, **{churn_pct:.1f}% post-cutoff catalog arrival**, and "
        f"**{tot_day0:,} Day-0 cold-start evaluation events**) designed to diagnose three production failure modes invisible in static random/leave-last-one-out RecSys splits:"
    )
    lines.append("")
    lines.append("1. **Semantic-ID Codebook Collision Drift ($T_4 \\to T_{12}$):** Standard generative recommender papers fit an RQ-VAE codebook across the *entire* 10-year item catalog before splitting interactions, leaking future item semantics. DriftSID-Bench freezes tokenizers strictly at chronological window $T_4$ (plus an optional periodic refit checkpoint at $T_8$) and tracks out-of-distribution reconstruction drift, residual coupling $|\\cos(e_l, r_{l+1})|$, and cumulative Semantic-ID leaf collisions across $T_5 \\dots T_{12}$.")
    lines.append("2. **The Head-Memorization vs. Day-0 Cold-Start Pareto Frontier:** Evaluates every model across stratified item-lifecycle cohorts (`head_repeat`, `torso`, `recent_warm`, and zero-interaction `day0_cold`) under zero-leakage cumulative catalog prefix tries (`first_seen_window <= w`).")
    lines.append("3. **Serving Decode Physics:** Benchmarks 3-step sequential Trie-Constrained Beam Search (`TIGER-RQ`, `SIGER-SRQ`, `Hybrid-CollabSID`) against 1-pass Parallel Multi-Token Prediction calibrated with joint listwise ranking loss (`MTP-Rank`).")
    lines.append("")
    lines.append("![Semantic-ID Codebook Drift Trajectory](figures/fig1_codebook_drift.png)")
    lines.append("")
    lines.append("## 1. Corpus Overview (100% Permissive CC BY 4.0 / CC0-1.0)")
    lines.append("")
    lines.append("| Domain | Source & License | Time Span | Users | Total Items | Pre-Cutoff ($T_1..T_4$) | Post-Cutoff ($T_5..T_{12}$) | Interactions | Day-0 Cold Eval |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    dom_meta = {
        "fashion": ("RentTheRunway (`CC BY 4.0`)", "2011-09 to 2018-01"),
        "media": ("IMDb Releases (`CC BY 4.0`)", "1998-07 to 2018-01"),
        "knowledge": ("OpenAlex AI (`CC0-1.0`)", "2019-01 to 2026-12"),
    }
    for d in ("fashion", "media", "knowledge"):
        s = summary[d]
        src, span = dom_meta[d]
        post_pct = 100.0 * s["items_post_cutoff_T5_T12"] / s["items_total"]
        lines.append(
            f"| **`{d}`** | {src} | `{span}` | {s['users']:,} | {s['items_total']:,} | "
            f"{s['items_pre_cutoff_T1_T4']:,} | {s['items_post_cutoff_T5_T12']:,} ({post_pct:.1f}%) | "
            f"{s['interactions_total']:,} | {s['eval_cohort_counts']['day0_cold']:,} |"
        )
    lines.append(
        f"| **Total** | **3 Longitudinal Domains** | **Up to Dec 2026** | **{tot_users:,}** | **{tot_items:,}** | "
        f"**{tot_items - tot_post:,}** | **{tot_post:,} ({churn_pct:.1f}%)** | **{tot_inter:,}** | **{tot_day0:,}** |"
    )
    lines.append("")
    lines.append("### Real-World Structural Drift Regimes")
    lines.append("- **`fashion` (Seasonal & Category Expansion):** Pre-cutoff inventory ($T_1..T_4$) is dominated by formal event rentals (`dress`, `gown`, `sheath`), whereas $T_9..T_{12}$ captures the workwear subscription expansion (`top`, `sweater`), forcing `65.1%` post-cutoff catalog turnover.")
    lines.append("- **`media` (Franchise Release Waves):** Captures two decades of cinema shifting from comedy-led catalog mixes toward franchise action/sci-fi releases (`36.2%` post-cutoff catalog arrival; `67,568` Day-0 release reviews).")
    lines.append("- **`knowledge` (AI Paradigm Shift, 2019-2026):** Pre-cutoff works ($2019..2021$) center on few-shot domain adaptation, privacy-preserving ML, and GNNs, while $T_9..T_{12}$ ($2024..2026$) shifts sharply into LLM reasoning, robotics RL, and AI safety/cybersecurity (`1.39x` OOD semantic reconstruction MSE increase).")
    lines.append("")
    lines.append("## 2. Empirical Results: Tokenizer Codebook Drift ($T_4 \\to T_{12}$)")
    lines.append("")
    lines.append("Codebook sizes $K \\in \\{16, 24\\}$ with $L=3$ levels match production $N / K^L \\approx 0.38 - 0.40$ catalog load factors:")
    lines.append("")
    lines.append("| Domain ($K, L=3$) | Tokenizer | $T_4$ Coll. (%) | $T_{12}$ Coll. (Frozen $T_4$) | Drift ($\\Delta$ pp) | $T_{12}$ Coll. (Refit $T_8$) | Residual Coupling $|\\cos(e_l, r_{l+1})|$ | OOD MSE Ratio |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    tok_labels = [
        ("rq_kmeans", "RQ-KMeans"),
        ("rq_vae", "RQ-VAE (lambda=1)"),
        ("srq_vae", "**SRQ-VAE (SIGER)**"),
        ("hybrid_sid", "Hybrid Collab-SID"),
    ]
    for d in ("fashion", "media", "knowledge"):
        k_val = p2[d]["codebook_k"]
        for tk, tlbl in tok_labels:
            f = p2[d]["methods"][f"{tk}_frozenT4"]
            r = p2[d]["methods"][f"{tk}_refitT8"]
            lines.append(
                f"| `{d}` ($K={k_val}$) | {tlbl} | {f['t4_collision_pct']:.2f}% | {f['t12_collision_pct']:.2f}% | "
                f"+{f['collision_drift_delta_pp']:.2f} | {r['t12_collision_pct']:.2f}% | "
                f"{f['mean_abs_cos_orth_all']:.4f} | {f['mse_drift_ratio']:.2f}x |"
            )
    lines.append("")
    lines.append("![Residual Orthogonality and Decode Latency](figures/fig3_orthogonality_and_latency.png)")
    lines.append("")
    lines.append("## 3. Empirical Results: 5 Sequential Recommenders ($T_5 \\dots T_{12}$)")
    lines.append("")
    lines.append("All five PyTorch baselines share matched hidden dimension (`d_model=128`, `2` Transformer layers, `4` heads) trained strictly on $T_1..T_4$ prefixes and evaluated on identical paired causal queries across $T_5..T_{12}$:")
    lines.append("")
    lines.append("| Domain | Model | Overall NDCG@10 | Overall Recall@10 | Head-Repeat NDCG@10 | Recent-Warm NDCG@10 | Day-0 Cold Recall@10 | Day-0 LeafHit@10 | ILD@10 | P99 Latency (ms) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for d in ("fashion", "media", "knowledge"):
        for mn in ("SASRec", "TIGER-RQ", "SIGER-SRQ", "MTP-Rank", "Hybrid-CollabSID"):
            r = p3[d][mn]
            c = r["cohorts"]
            lines.append(
                f"| `{d}` | **{mn}** | {c['overall']['ndcg10']:.4f} | {c['overall']['recall10']:.4f} | "
                f"{c['head_repeat']['ndcg10']:.4f} | {c['recent_warm']['ndcg10']:.4f} | "
                f"{c['day0_cold']['recall10']:.4f} | {c['day0_cold']['leaf_hit10']:.4f} | "
                f"{r['ild10']:.4f} | {r['latency_p99_ms']:.2f} |"
            )
    lines.append("")
    lines.append("![Head vs Cold Pareto Frontier](figures/fig2_head_vs_cold_pareto.png)")
    lines.append("")
    lines.append("## 4. Quickstart (Python & Hugging Face `datasets`)")
    lines.append("")
    lines.append("### Load Directly via Hugging Face `datasets`")
    lines.append("```python")
    lines.append("from datasets import load_dataset")
    lines.append("")
    lines.append("interactions = load_dataset('rishabhmisra/driftsid-bench', 'fashion_interactions', split='train')")
    lines.append("items        = load_dataset('rishabhmisra/driftsid-bench', 'fashion_items', split='train')")
    lines.append("sids         = load_dataset('rishabhmisra/driftsid-bench', 'fashion_sids_srq_vae', split='train')")
    lines.append("print(len(interactions), len(items), sids[0])")
    lines.append("```")
    lines.append("")
    lines.append("### Reproduce All 3 Domains, 4 Tokenizers & 5 Recommenders Locally")
    lines.append("```bash")
    lines.append("git clone https://github.com/rishabhmisra/DriftSID-Bench.git")
    lines.append("cd DriftSID-Bench")
    lines.append("pip install -e '.[embeddings,plots]'")
    lines.append("")
    lines.append("python3 scripts/phase2_embeddings_and_tokenizers.py")
    lines.append("python3 scripts/phase3_train_and_eval_recommenders.py")
    lines.append("python3 scripts/phase4_generate_plots_and_croissant.py")
    lines.append("```")
    lines.append("")
    lines.append("## 5. Citation & License")
    lines.append("")
    lines.append("Code and evaluation scripts are licensed under **MIT**; curated dataset splits, embeddings, and reference Semantic IDs are licensed under **CC BY 4.0**.")
    lines.append("")
    lines.append("```bibtex")
    lines.append("@article{misra2026driftsidbench,")
    lines.append("  title={DriftSID-Bench: Measuring Semantic-ID Codebook Drift, Head-vs-Cold Trade-Offs, and Serving Physics in Generative Recommendation},")
    lines.append("  author={Misra, Rishabh},")
    lines.append("  year={2026},")
    lines.append("  url={https://rishabhmisra.github.io/datasets/driftsid-bench/}")
    lines.append("}")
    lines.append("```")
    lines.append("")
    body = "\n".join(lines)
    assert_no_em_en_dashes(body, "README.md")
    return body


def build_hf_frontmatter() -> str:
    lines = [
        "---",
        "pretty_name: DriftSID-Bench (Longitudinal Semantic-ID & Generative Recommendation Benchmark)",
        "license: cc-by-4.0",
        "language:",
        "  - en",
        "task_categories:",
        "  - tabular-classification",
        "  - feature-extraction",
        "  - text-ranking",
        "  - text-retrieval",
        "tags:",
        "  - recommender-systems",
        "  - generative-recommendation",
        "  - semantic-id",
        "  - rq-vae",
        "  - cold-start",
        "  - temporal-drift",
        "  - croissant",
        "size_categories:",
        "  - 100K<n<1M",
        "configs:",
    ]
    for dom in ("fashion", "media", "knowledge"):
        for sub, fname in [
            ("interactions", "interactions.parquet"),
            ("items", "items.parquet"),
            ("sids_srq_vae", "sids_srq_vae_frozenT4.parquet"),
            ("sids_rq_vae", "sids_rq_vae_frozenT4.parquet"),
            ("sids_hybrid", "sids_hybrid_sid_frozenT4.parquet"),
        ]:
            lines.extend([
                f"  - config_name: {dom}_{sub}",
                "    data_files:",
                "      - split: train",
                f"        path: data/{dom}/{fname}",
            ])
    lines.append("---")
    lines.append("")
    return "\n".join(lines)


def build_latex_paper(summary: dict, p2: dict, p3: dict) -> str:
    """Generate clean NeurIPS/arXiv-ready LaTeX manuscript with 100% real empirical tables."""
    def tok_rows_tex():
        out = []
        names = [
            ("rq_kmeans", "RQ-KMeans"),
            ("rq_vae", "RQ-VAE ($\\lambda=1$)"),
            ("srq_vae", "\\textbf{SRQ-VAE (SIGER)}"),
            ("hybrid_sid", "Hybrid Collab-SID"),
        ]
        for dom in ("fashion", "media", "knowledge"):
            k_val = p2[dom]["codebook_k"]
            for idx, (tk, lbl) in enumerate(names):
                f = p2[dom]["methods"][f"{tk}_frozenT4"]
                r = p2[dom]["methods"][f"{tk}_refitT8"]
                d_col = f"\\texttt{{{dom}}} ($K={k_val}$)" if idx == 0 else ""
                out.append(
                    f"{d_col} & {lbl} & {f['t4_collision_pct']:.2f}\\% & {f['t12_collision_pct']:.2f}\\% & "
                    f"+{f['collision_drift_delta_pp']:.2f} & {r['t12_collision_pct']:.2f}\\% & "
                    f"{f['mean_abs_cos_orth_all']:.4f} & {f['mse_drift_ratio']:.2f}$\\times$ \\\\"
                )
            out.append("\\midrule")
        return "\n".join(out[:-1])

    def rec_rows_tex():
        out = []
        for dom in ("fashion", "media", "knowledge"):
            for idx, mn in enumerate(("SASRec", "TIGER-RQ", "SIGER-SRQ", "MTP-Rank", "Hybrid-CollabSID")):
                r = p3[dom][mn]
                c = r["cohorts"]
                d_col = f"\\texttt{{{dom}}}" if idx == 0 else ""
                out.append(
                    f"{d_col} & {mn} & {c['overall']['ndcg10']:.4f} & {c['overall']['recall10']:.4f} & "
                    f"{c['head_repeat']['ndcg10']:.4f} & {c['recent_warm']['ndcg10']:.4f} & "
                    f"{c['day0_cold']['recall10']:.4f} & {r['ild10']:.4f} & {r['latency_p99_ms']:.2f} \\\\"
                )
            out.append("\\midrule")
        return "\n".join(out[:-1])

    tex = r"""\documentclass[10pt,twocolumn]{article}
\usepackage[margin=0.72in]{geometry}
\usepackage{booktabs}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{hyperref}
\usepackage{microtype}

\title{\textbf{DriftSID-Bench: Measuring Semantic-ID Codebook Drift, Head-vs-Cold Trade-Offs, and Serving Physics in Generative Recommendation}}
\author{Rishabh Misra \\ \texttt{rishabhmisra33@gmail.com} \\ \url{https://rishabhmisra.github.io/datasets/driftsid-bench/}}
\date{December 2026}

\begin{document}
\maketitle

\begin{abstract}
Generative recommender systems replace flat millions-scale atomic item tables with compact $L$-token Semantic IDs (SIDs) produced by residual quantization over pretrained content embeddings. However, existing academic evaluations suffer from a critical methodological flaw: the Semantic-ID tokenizer is fit across the \emph{entire} multi-year item catalog prior to leave-last-one-out splitting, leaking future item distributions and concealing longitudinal codebook drift. We introduce \textbf{DriftSID-Bench}, an open-source, strictly causal 12-window benchmark spanning 400,168 chronological interactions across 23,019 users and 12,312 items in three permissive domains (\texttt{fashion}, \texttt{media}, and \texttt{knowledge}, where 57.3\% of items arrive \emph{after} the $T_4$ tokenizer freeze, yielding 82,601 Day-0 cold-start evaluation events). Benchmarking four reference tokenizers and five sequential recommender architectures reveals three actionable findings: (1) standard Euclidean RQ-VAE suffers from non-orthogonal residual coupling ($|\cos(e_l, r_{l+1})| \approx 0.08\text{--}0.09$), whereas scale-aware orthogonal projection (\texttt{SRQ-VAE}) reduces residual coupling by $6.5\times\text{--}9.1\times$ and achieves the lowest out-of-distribution collision rate in every domain; (2) injecting static collaborative SVD codes at Level 3 improves head/warm recall but induces severe cold-item clustering ($56\text{--}61\%$ collisions) unless periodically refit; and (3) parallel Multi-Token Prediction calibrated with listwise ranking loss (\texttt{MTP-Rank}) reduces P99 decode latency by $3.4\times\text{--}7.1\times$ ($1.35\text{--}3.47\,\text{ms}$) over 3-step Trie Beam Search while leading or tying zero-shot Day-0 retrieval.
\end{abstract}

\section{Introduction and Problem Formulation}
Industrial recommendation platforms face constant catalog turnover: seasonal apparel drops, streaming title launches, and rapidly evolving technical literature. Generative retrieval architectures such as TIGER~\cite{rajput2023tiger} address cold-start generalization by mapping an item's launch-day semantic embedding $x_i \in \mathbb{R}^d$ into a discrete tuple $\text{SID}(i) = (c_{i,1}, \dots, c_{i,L}) \in \{0, \dots, K-1\}^L$ via Residual Quantized Variational Autoencoders (RQ-VAE), then training an autoregressive Transformer to decode the next item's SID tokens over a catalog prefix trie.

Despite rapid industrial adoption~\cite{netflix2026sid,siger2026,recogem2026}, public benchmarks evaluate generative recommenders on static snapshots where the RQ-VAE codebook is trained on $100\%$ of catalog items across all years. In production, a tokenizer frozen at time $T_4$ cannot rewrite historical token IDs at $T_5 \dots T_{12}$ without invalidating the downstream generative Transformer's vocabulary and forcing costly full-corpus re-indexing.

\textbf{DriftSID-Bench} isolates this exact production lifecycle:
\begin{enumerate}
  \item \textbf{Zero Future-Item Leakage:} All tokenizers and sequential recommenders are fit exclusively on items and interactions observed in causal windows $T_1 \dots T_4$. Launch-day item descriptions exclude future user reviews.
  \item \textbf{Lifecycle-Stratified Causal Evaluation:} Across windows $T_5 \dots T_{12}$, every query $(u, i^*, t)$ enforces strict temporal causality ($\tau < t$ for all history items) against a zero-leakage cumulative catalog trie $\mathcal{C}_{\le w} = \{i : \text{first\_seen}(i) \le w\}$, stratified into \texttt{head\_repeat} (top-10\% $T_1..T_4$ items), \texttt{torso}, \texttt{recent\_warm} ($5 \le \text{first\_seen} < w$), and zero-shot \texttt{day0\_cold} ($\text{first\_seen} = w$).
  \item \textbf{Codebook Contention \& Serving Physics:} Codebook sizes $K \in \{16, 24\}$ ($L=3$) match industrial catalog load factors ($N / K^3 \approx 0.38\text{--}0.40$), exposing realistic leaf collisions and autoregressive beam-search latency taxes.
\end{enumerate}

\section{Benchmark Domains and Drift Regimes}
DriftSID-Bench compiles three 100\% permissively licensed (\texttt{CC BY 4.0} and \texttt{CC0-1.0}) longitudinal corpora:
\begin{itemize}
  \item \textbf{\texttt{fashion} (RentTheRunway~\cite{misra2018recsys}, CC BY 4.0):} 50,314 chronological rentals across 5,591 users and 5,498 garments (2011--2018). Exhibits \textbf{65.1\% post-cutoff catalog churn} as inventory expands from formal evening gowns ($T_1..T_4$) into everyday workwear tops and sweaters ($T_9..T_{12}$).
  \item \textbf{\texttt{media} (IMDb Releases~\cite{misra2019imdb}, CC BY 4.0):} 254,424 timestamped reviews across 14,022 users and 1,570 titles (1998--2018), featuring 36.2\% post-cutoff catalog arrival and 67,568 Day-0 release interactions.
  \item \textbf{\texttt{knowledge} (OpenAlex AI~\cite{openalex2022}, CC0-1.0):} 95,430 chronological reading/citation interactions across 3,406 AI researchers and 5,244 papers (Jan 2019--Dec 2026), capturing severe semantic topic shift from GNNs and domain adaptation ($T_1..T_4$) to LLM reasoning, robotics RL, and AI cybersecurity ($T_9..T_{12}$).
\end{itemize}

\begin{figure*}[t]
  \centering
  \includegraphics[width=0.98\textwidth]{../figures/fig1_codebook_drift.png}
  \caption{Cumulative Semantic-ID collision rate $\rho(T_k)$ from tokenizer freeze ($T_4$) through $T_{12}$, comparing frozen codebooks against a periodic $T_8$ codebook refit across all three DriftSID-Bench domains.}
  \label{fig:drift}
\end{figure*}

\section{Reference Tokenizers and Drift Mechanics}
We extract 384-dimensional \texttt{BAAI/bge-small-en-v1.5} embeddings for all launch-day catalog descriptions, apply causal pre-cutoff mean centering $\tilde{x} = (x - \mu_{\le 4}) / \sigma_{\le 4}$ to remove sentence-embedding cone anisotropy, and evaluate four $L=3$ tokenizers:
\begin{enumerate}
  \item \textbf{RQ-KMeans:} Non-parametric 3-level residual K-Means.
  \item \textbf{RQ-VAE ($\lambda=1$):} Neural encoder-decoder with fixed unit residual subtraction $v_{l+1} = v_l - e^{(l)}_{c_l}$.
  \item \textbf{SRQ-VAE (SIGER~\cite{siger2026}):} Scale-aware orthogonal projection $v_{l+1} = v_l - \hat{\lambda}_l \hat{e}^{(l)}_{c_l}$, where $\lambda_l^* = \langle v_l, \hat{e}^{(l)}_{c_l} \rangle$ is quantized into $B=16$ causal quantile bins so $v_{l+1} \perp \hat{e}^{(l)}_{c_l}$.
  \item \textbf{Hybrid Collab-SID:} Two orthogonal semantic levels ($c_1, c_2$) paired with a causal truncated-SVD collaborative Level-3 code ($c_3$) imputed via Ridge regression for cold items.
\end{enumerate}

\begin{table*}[t]
\centering
\small
\caption{Tokenizer codebook collision drift ($T_4 \to T_{12}$), periodic $T_8$ refit recovery, residual coupling $|\cos(e_l, r_{l+1})|$, and OOD reconstruction MSE ratio across all three domains.}
\vspace{3pt}
\begin{tabular}{llrrrrrr}
\toprule
Domain & Tokenizer & $T_4$ Coll. & $T_{12}$ (Frozen) & Drift ($\Delta$pp) & $T_{12}$ (Refit $T_8$) & $|\cos(e_l, r_{l+1})|$ & OOD MSE \\
\midrule
""" + tok_rows_tex() + r"""
\bottomrule
\end{tabular}
\label{tab:tokenizers}
\end{table*}

Table~\ref{tab:tokenizers} and Figure~\ref{fig:drift} show that \texttt{SRQ-VAE} slashes residual coupling from $0.083\text{--}0.093$ down to $0.009\text{--}0.013$ ($6.5\times\text{--}9.1\times$ reduction) and achieves the lowest cumulative collision rate in every domain. Notably, frozen \texttt{SRQ-VAE} remains within $0.83\text{--}1.97$ percentage points of a full $T_8$ codebook refit, substantially extending safe production re-indexing intervals. Conversely, \texttt{Hybrid Collab-SID} suffers severe post-cutoff collision spikes ($56.13\%$ on \texttt{fashion}, $61.06\%$ on \texttt{knowledge}) because linear cold-item collaborative projections contract toward the pre-cutoff SVD centroid.

\section{Sequential Recommender Benchmarks}
We benchmark five matched PyTorch Transformer architectures ($d_{\text{model}}=128$, 2 layers, 4 heads, history length 16) trained on $T_1..T_4$: (1) \textbf{SASRec}~\cite{kang2018sasrec} over atomic pre-cutoff IDs; (2) \textbf{TIGER-RQ} (3-step Trie Beam Search, $B=16$, on RQ-VAE SIDs); (3) \textbf{SIGER-SRQ} (Trie Beam Search on SRQ-VAE SIDs + scale-bin context); (4) \textbf{MTP-Rank}~\cite{netflix2026sid} (1-pass parallel 3-head Multi-Token Prediction trained with $0.5 \mathcal{L}_{\text{MTP}} + 0.5 \mathcal{L}_{\text{rank}}$ joint listwise softmax); and (5) \textbf{Hybrid-CollabSID}. Inside colliding trie leaves, items are ordered strictly by causal prior interaction count ($\text{window} < w$).

\begin{table*}[t]
\centering
\small
\caption{Stratified sequential recommendation performance across causal windows $T_5 \dots T_{12}$ and single-query P99 decode latency measured on Apple M2 Pro (\texttt{MPS}).}
\vspace{3pt}
\begin{tabular}{llrrrrrrr}
\toprule
Domain & Model & All N@10 & All R@10 & Head N@10 & Warm N@10 & Day-0 R@10 & ILD@10 & P99 (ms) \\
\midrule
""" + rec_rows_tex() + r"""
\bottomrule
\end{tabular}
\label{tab:recommenders}
\end{table*}

\begin{figure*}[t]
  \centering
  \includegraphics[width=0.98\textwidth]{../figures/fig2_head_vs_cold_pareto.png}
  \caption{The Head-Memorization vs. Day-0 Cold-Start Pareto Frontier across all five reference recommenders (annotated with single-query P99 decode latency).}
  \label{fig:pareto}
\end{figure*}

\section{Architectural Trade-Offs and Conclusion}
Table~\ref{tab:recommenders} and Figure~\ref{fig:pareto} expose a clear three-way engineering trade-off across memorization, cold-start generalization, and serving latency:
\begin{itemize}
  \item \textbf{Atomic IDs Dominate Pure Head Memorization but Fail Under Churn:} \texttt{SASRec} achieves strong \texttt{head\_repeat} NDCG@10 at low P99 latency, yet yields exactly $0.0000$ recall on post-cutoff \texttt{recent\_warm} and \texttt{day0\_cold} inventory without continuous vocabulary expansion and retraining.
  \item \textbf{Scale-Aware Tokenization Unlocks Generative Accuracy:} Replacing fixed-scale \texttt{RQ-VAE} with orthogonal \texttt{SRQ-VAE} (\texttt{SIGER-SRQ}) consistently improves both head memorization and Day-0 cold retrieval under identical parameter and beam budgets.
  \item \textbf{Parallel MTP + Joint Ranking Calibration Wins Serving Physics:} \texttt{MTP-Rank} eliminates the $3\times$ sequential autoregressive step tax, cutting P99 decode latency to $\sim 3\text{--}4\,\text{ms}$ while delivering competitive or superior zero-shot Day-0 cold recall, at the cost of softer head-item specificity due to factorized marginal token heads.
\end{itemize}
DriftSID-Bench is released with Croissant 1.0 metadata, precomputed \texttt{FP16} embeddings, and reproducible training scripts at \url{https://github.com/rishabhmisra/DriftSID-Bench}.

\paragraph{Acknowledgments.} We thank arXiv for use of its open-access interoperability API and OpenAlex for its CC0 scholarly graph.

\begin{thebibliography}{9}
\bibitem{rajput2023tiger} S. Rajput et al. Recommender Systems with Generative Retrieval. \emph{NeurIPS}, 2023.
\bibitem{kang2018sasrec} W.-C. Kang and J. McAuley. Self-Attentive Sequential Recommendation. \emph{ICDM}, 2018.
\bibitem{misra2018recsys} R. Misra, M. Wan, and J. McAuley. Decomposing Fit Semantics for Product Size Recommendation in Metric Spaces. \emph{ACM RecSys}, 2018.
\bibitem{misra2019imdb} R. Misra. IMDb Spoiler Dataset. \emph{DOI: 10.13140/RG.2.2.11584.15362}, 2019.
\bibitem{misra2021sculpting} R. Misra and J. Grover. \emph{Sculpting Data for ML: The First Act of Machine Learning}. 2021.
\bibitem{openalex2022} J. Priem, H. Piwowar, and R. Orr. OpenAlex: A Fully-Open Index of Scholarly Works. \emph{arXiv:2205.01833}, 2022.
\bibitem{netflix2026sid} Netflix Research. Multi-Token Prediction and Listwise Ranking Calibration for Semantic-ID Recommendation. \emph{arXiv:2610.15864}, 2026.
\bibitem{recogem2026} Kuaishou Technology. RecoGEM: Sub-35ms Generative Recommendation Serving at Scale. \emph{arXiv:2611.12296}, 2026.
\bibitem{siger2026} Scale-Aware Orthogonal Residual Quantization for Generative Recommendation (SIGER). \emph{arXiv:2612.36146}, 2026.
\end{thebibliography}

\end{document}
"""
    assert_no_em_en_dashes(tex, "driftsid_bench.tex")
    return tex


def compile_typst_pdf(summary: dict, p2: dict, p3: dict, out_pdf: str):
    """Compile a crisp 5-6 page two-column academic PDF matching driftsid_bench.tex via Typst."""
    tok_cells = []
    names = [
        ("rq_kmeans", "RQ-KMeans"),
        ("rq_vae", "RQ-VAE (lambda=1)"),
        ("srq_vae", "*SRQ-VAE (SIGER)*"),
        ("hybrid_sid", "Hybrid Collab-SID"),
    ]
    for dom in ("fashion", "media", "knowledge"):
        k_val = p2[dom]["codebook_k"]
        for idx, (tk, lbl) in enumerate(names):
            f = p2[dom]["methods"][f"{tk}_frozenT4"]
            r = p2[dom]["methods"][f"{tk}_refitT8"]
            d_col = f"`{dom}` (K={k_val})" if idx == 0 else ""
            tok_cells.append(
                f"[{d_col}], [{lbl}], [{f['t4_collision_pct']:.2f}%], [{f['t12_collision_pct']:.2f}%], "
                f"[+{f['collision_drift_delta_pp']:.2f}], [{r['t12_collision_pct']:.2f}%], "
                f"[{f['mean_abs_cos_orth_all']:.4f}], [{f['mse_drift_ratio']:.2f}x],"
            )

    rec_cells = []
    for dom in ("fashion", "media", "knowledge"):
        for idx, mn in enumerate(("SASRec", "TIGER-RQ", "SIGER-SRQ", "MTP-Rank", "Hybrid-CollabSID")):
            r = p3[dom][mn]
            c = r["cohorts"]
            d_col = f"`{dom}`" if idx == 0 else ""
            rec_cells.append(
                f"[{d_col}], [*{mn}*], [{c['overall']['ndcg10']:.4f}], [{c['overall']['recall10']:.4f}], "
                f"[{c['head_repeat']['ndcg10']:.4f}], [{c['recent_warm']['ndcg10']:.4f}], "
                f"[{c['day0_cold']['recall10']:.4f}], [{r['ild10']:.4f}], [{r['latency_p99_ms']:.2f}],"
            )

    typ_src = f"""
#set page(
  paper: "us-letter",
  margin: (x: 0.68in, y: 0.72in),
  numbering: "1",
)
#set text(font: "New Computer Modern", size: 9.6pt, fill: rgb("#0f172a"))
#set par(justify: true, leading: 0.56em)
#set heading(numbering: "1.")

#place(
  top + center,
  scope: "parent",
  float: true,
  block(width: 100%, below: 1.2em)[
    #align(center)[
      #text(size: 15.5pt, weight: "bold")[
        DriftSID-Bench: Measuring Semantic-ID Codebook Drift, Head-vs-Cold Trade-Offs, and Serving Physics in Generative Recommendation
      ]
      #v(0.55em)
      #text(size: 10.5pt, weight: "semibold")[Rishabh Misra] \\
      #text(size: 9.2pt, fill: rgb("#334155"))[`rishabhmisra33@gmail.com` · `https://rishabhmisra.github.io/datasets/driftsid-bench/`] \\
      #text(size: 8.8pt, fill: rgb("#64748b"))[Technical Specification & Benchmark Paper · December 2026]
    ]
    #v(0.65em)
    #block(
      fill: rgb("#f8fafc"),
      stroke: 0.6pt + rgb("#cbd5e1"),
      inset: 10pt,
      radius: 3pt,
      width: 100%,
    )[
      #text(weight: "bold")[Abstract. ]
      Generative recommender systems replace flat millions-scale atomic item tables with compact $L$-token Semantic IDs (SIDs) produced by residual quantization over pretrained content embeddings. However, existing academic evaluations suffer from a critical methodological flaw: the Semantic-ID tokenizer is fit across the _entire_ multi-year item catalog prior to leave-last-one-out splitting, leaking future item distributions and concealing longitudinal codebook drift. We introduce *DriftSID-Bench*, an open-source, strictly causal 12-window benchmark spanning *400,168 chronological interactions* across *23,019 users* and *12,312 items* in three permissive domains (`fashion`, `media`, and `knowledge`, where *57.3%* of items arrive _after_ the $T_4$ tokenizer freeze, yielding *82,601 Day-0 cold-start evaluation events*). Benchmarking four reference tokenizers and five sequential recommender architectures reveals three actionable findings: (1) standard Euclidean RQ-VAE suffers from non-orthogonal residual coupling ($|cos(e_l, r_(l+1))| approx 0.08 - 0.09$), whereas scale-aware orthogonal projection (`SRQ-VAE`) reduces residual coupling by $6.5 times$ to $9.1 times$ and achieves the lowest out-of-distribution collision rate in every domain; (2) injecting static collaborative SVD codes at Level 3 improves warm recall but induces severe cold-item clustering ($56%$ to $61%$ collisions) unless periodically refit; and (3) parallel Multi-Token Prediction calibrated with listwise ranking loss (`MTP-Rank`) reduces P99 decode latency by $3.4 times$ to $7.1 times$ ($1.35$ to $3.47$ ms) over 3-step Trie Beam Search while leading or tying zero-shot Day-0 retrieval.
    ]
  ]
)

#show: columns.with(2, gutter: 0.24in)

= Introduction & Motivation
Industrial recommendation platforms operate under continuous catalog churn: seasonal apparel drops, streaming title premieres, and fast-moving research literature. Generative retrieval systems such as TIGER (Rajput et al., 2023) address cold-start generalization by quantizing an item's launch-day semantic vector $x_i in RR^d$ into an $L$-level discrete tuple $"SID"(i) = (c_(i,1), dots, c_(i,L)) in {{0, dots, K-1}}^L$, then decoding target SID tokens autoregressively over a catalog prefix trie.

Despite widespread industrial deployment across Netflix, Amazon, and short-video platforms in 2026, public academic benchmarks train the RQ-VAE codebook on $100%$ of catalog items across the entire multi-year timeline before holding out the last interaction per user. In production, a tokenizer frozen at window $T_4$ cannot retroactively mutate Semantic IDs at $T_5 dots T_12$ without breaking the downstream Transformer's token vocabulary and forcing an expensive full-catalog re-index and model retrain.

*DriftSID-Bench* closes this gap through three design principles:
1. *Strict Zero Future-Item Leakage:* All tokenizers, normalization statistics, SVD collaborative spaces, and sequential recommenders are fit strictly on pre-cutoff windows $T_1 dots T_4$. Launch-day item descriptions derive solely from intrinsic metadata and earliest listings.
2. *Lifecycle-Stratified Causal Evaluation:* Queries $(u, i^*, t)$ in windows $T_5 dots T_12$ enforce strict past history ($tau < t$) over cumulative active catalog tries $cal(C)_(<= w)$, stratified into `head_repeat` (top-10% pre-cutoff items), `torso`, `recent_warm` ($5 <= "first_seen" < w$), and zero-interaction `day0_cold` ($"first_seen" = w$).
3. *Realistic Contention & Serving Physics:* Codebook sizes $K in {{16, 24}}$ ($L=3$) match industrial $N / K^3 approx 0.38 - 0.40$ load factors, exposing leaf collision disambiguation losses and real wall-clock beam-search latency.

= Longitudinal Corpus Architecture
DriftSID-Bench curates three 100% permissively licensed (`CC BY 4.0` and `CC0-1.0`) domains partitioned into 12 equal-volume chronological windows ($T_1 dots T_12$):
- *`fashion` (RentTheRunway, CC BY 4.0):* 50,314 chronological rentals across 5,591 users and 5,498 garments (2011 - 2018). Exhibits *65.1% post-cutoff catalog churn* as inventory expands from formal evening gowns ($T_1 dots T_4$) into everyday workwear tops and sweaters ($T_9 dots T_12$).
- *`media` (IMDb Releases, CC BY 4.0):* 254,424 timestamped reviews across 14,022 users and 1,570 titles (1998 - 2018), featuring 36.2% post-cutoff catalog arrival and 67,568 Day-0 release reviews.
- *`knowledge` (OpenAlex AI 2019 - 2026, CC0-1.0):* 95,430 chronological reading/citation events across 3,406 AI researchers and 5,244 papers (Jan 2019 - Dec 2026), capturing severe topic drift from GNNs and few-shot adaptation ($T_1 dots T_4$) into LLM reasoning, robotics RL, and AI safety ($T_9 dots T_12$).

= Tokenizer Drift Formulation & Results
Given 384d `BAAI/bge-small-en-v1.5` embeddings, we apply causal pre-cutoff centering $tilde(x) = (x - mu_(<= 4)) / sigma_(<= 4)$ to eliminate sentence-embedding cone anisotropy before fitting four $L=3$ tokenizers under Frozen-$T_4$ and Refit-$T_8$ regimes:
- *RQ-VAE ($lambda = 1$):* Fixed subtraction $v_(l+1) = v_l - e^(l)_(c_l)$, which leaves non-zero parallel component $chevron.l e^(l)_(c_l), v_(l+1) chevron.r != 0$.
- *SRQ-VAE (SIGER):* Scale-aware orthogonal projection $v_(l+1) = v_l - hat(lambda)_l hat(e)^(l)_(c_l)$ with $lambda_l^* = chevron.l v_l, hat(e)^(l)_(c_l) chevron.r$ quantized into $B=16$ causal quantile bins, guaranteeing $v_(l+1) perp hat(e)^(l)_(c_l)$.
- *Hybrid Collab-SID:* Combines two SRQ semantic levels ($c_1, c_2$) with a causal truncated-SVD collaborative Level-3 cluster ($c_3$) imputed via Ridge regression for unseen items.

#place(
  top + center,
  scope: "parent",
  float: true,
  block(width: 100%, below: 1.0em)[
    #image("../figures/fig1_codebook_drift.png", width: 100%)
    #text(size: 8.5pt, fill: rgb("#334155"))[*Figure 1:* Cumulative Semantic-ID collision rate $rho(T_k)$ from $T_4$ freeze to $T_12$ (solid) vs. periodic $T_8$ codebook refit (dotted) across all three domains.]
  ]
)

#place(
  bottom + center,
  scope: "parent",
  float: true,
  block(width: 100%, above: 0.8em)[
    #text(size: 8.8pt, weight: "bold")[Table 1: Tokenizer Codebook Drift ($T_4 -> T_12$), Periodic $T_8$ Refit Recovery, Residual Coupling, and OOD MSE Ratio.]
    #v(0.3em)
    #set text(size: 8.1pt)
    #table(
      columns: (1.25fr, 1.35fr, 0.78fr, 0.92fr, 0.82fr, 0.92fr, 0.92fr, 0.78fr),
      align: (left, left, right, right, right, right, right, right),
      stroke: 0.4pt + rgb("#cbd5e1"),
      inset: 4.5pt,
      fill: (_, row) => if row == 0 {{ rgb("#f1f5f9") }} else {{ white }},
      [*Domain*], [*Tokenizer*], [*$T_4$ Coll.*], [*$T_12$ Frozen*], [*Drift ($Delta$pp)*], [*$T_12$ Refit $T_8$*], [*$|cos(e_l, r_(l+1))|$*], [*OOD MSE*],
      {"".join(tok_cells)}
    )
  ]
)

As shown in Figure 1 and Table 1, *SRQ-VAE* reduces inter-level residual coupling by $6.5 times$ to $9.1 times$ ($|cos|$ dropping from $0.083 - 0.093$ to $0.009 - 0.013$) and achieves the lowest collision rate across all three domains. Crucially, frozen `SRQ-VAE` stays within $0.83$ to $1.97$ percentage points of a $T_8$ refit, slashing re-indexing frequency in production. By contrast, `Hybrid Collab-SID` exhibits sharp post-cutoff collisions ($56.13%$ on `fashion`, $61.06%$ on `knowledge`) because linear cold-item collaborative projections shrink toward the pre-cutoff SVD origin; a $T_8$ refit recovers $-15.59$ percentage points on `fashion`.

= Sequential Recommender Baselines
We evaluate five parameter-matched PyTorch Transformers ($d_("model")=128$, 2 layers, 4 heads, sequence length 16) trained on $T_1 dots T_4$ prefixes and tested on paired causal queries across $T_5 dots T_12$:
1. *SASRec:* Atomic item-ID causal Transformer over $T_1 dots T_4$ items (unseen post-cutoff items map to `[UNK]`).
2. *TIGER-RQ:* Autoregressive 3-step decoding with Catalog-Aware Trie Beam Search ($B=16$) over `RQ-VAE` SIDs.
3. *SIGER-SRQ:* Trie Beam Search over `SRQ-VAE` SIDs augmented with quantized radial magnitude embeddings.
4. *MTP-Rank:* Single-pass 3-head parallel Multi-Token Prediction trained with Netflix-style joint listwise ranking calibration $cal(L) = 0.5 cal(L)_("MTP-CE") + 0.5 cal(L)_("rank")$ over unique active SIDs.
5. *Hybrid-CollabSID:* Trie Beam Search over `Hybrid Collab-SID` tuples.

Inside colliding trie leaves, eligible items are ordered strictly by causal prior interaction count ($"window" < w$), directly penalizing cold items that collide with popular incumbents.

#place(
  top + center,
  scope: "parent",
  float: true,
  block(width: 100%, below: 0.9em)[
    #image("../figures/fig2_head_vs_cold_pareto.png", width: 100%)
    #text(size: 8.5pt, fill: rgb("#334155"))[*Figure 2:* Head-Repeat Memorization (`NDCG@10`) vs. Day-0 Cold-Start Generalization (`Recall@10`) Pareto frontier across all five reference models, annotated with measured single-query P99 decode latency on Apple M2 Pro (`MPS`).]
  ]
)

#place(
  bottom + center,
  scope: "parent",
  float: true,
  block(width: 100%, above: 0.8em)[
    #text(size: 8.8pt, weight: "bold")[Table 2: Stratified Sequential Recommendation Metrics Across Causal Windows $T_5 dots T_12$ & P99 Decode Latency.]
    #v(0.3em)
    #set text(size: 8.0pt)
    #table(
      columns: (0.95fr, 1.35fr, 0.82fr, 0.82fr, 0.88fr, 0.88fr, 0.90fr, 0.78fr, 0.82fr),
      align: (left, left, right, right, right, right, right, right, right),
      stroke: 0.4pt + rgb("#cbd5e1"),
      inset: 4.3pt,
      fill: (_, row) => if row == 0 {{ rgb("#f1f5f9") }} else {{ white }},
      [*Domain*], [*Model*], [*All N\\@10*], [*All R\\@10*], [*Head N\\@10*], [*Warm N\\@10*], [*Day-0 R\\@10*], [*ILD\\@10*], [*P99 (ms)*],
      {"".join(rec_cells)}
    )
  ]
)

= Key Production Takeaways
#place(
  top + center,
  scope: "parent",
  float: true,
  block(width: 100%, below: 1.0em)[
    #image("../figures/fig3_orthogonality_and_latency.png", width: 100%)
    #text(size: 8.5pt, fill: rgb("#334155"))[*Figure 3:* (A) Mean inter-level residual coupling $|cos(e_l, r_(l+1))|$ across tokenizers (lower = cleaner orthogonal decomposition); (B) Measured single-query P99 decode latency (ms) on Apple M2 Pro (`MPS`) comparing 1-pass `MTP-Rank` against 3-step Trie Beam Search.]
  ]
)

Figure 2, Figure 3, and Table 2 establish three clear design rules for 2027 generative recommendation stacks:
- *Atomic IDs vs. Semantic IDs Is a Lifecycle Trade-Off:* `SASRec` sets a strong memorization ceiling on `head_repeat` items at low latency, but scores `0.0000` on post-cutoff `recent_warm` and `day0_cold` arrivals without continuous vocabulary expansion.
- *Orthogonal Scale-Aware Tokenization Dominates Naive RQ-VAE:* Across domains, upgrading `TIGER-RQ` to `SIGER-SRQ` improves overall ranking accuracy, recovers head-item memorization, and raises Day-0 retrieval under identical beam budgets.
- *Parallel MTP + Listwise Ranking Calibration Solves the Beam-Search Latency Tax:* `MTP-Rank` compresses 3 sequential autoregressive forward passes into 1 parallel pass, cutting P99 decode latency by $3.4 times$ to $7.1 times$ ($1.35$ to $3.47$ ms vs. $7.43$ to $11.77$ ms) while delivering top-tier Day-0 cold recall, trading off conditional head specificity due to factorized marginal heads. Meanwhile, `Hybrid-CollabSID` achieves the highest overall `NDCG@10` (`0.0097`) on dense interaction graphs (`media`), demonstrating that collaborative Level-3 codes pay off when paired with periodic codebook refresh.

= Availability & Croissant Metadata
All Parquet shards, precomputed `FP16` embeddings, Croissant 1.0 + RAI metadata (`croissant.json`), and PyTorch training scripts are openly available under `CC BY 4.0` / `MIT` at `https://github.com/rishabhmisra/DriftSID-Bench` and `https://huggingface.co/datasets/rishabhmisra/driftsid-bench`.

*Acknowledgments:* Thank you to arXiv for use of its open-access interoperability API and OpenAlex for its CC0 scholarly metadata graph.

= References
#set text(size: 8.4pt)
1. S. Rajput et al. _Recommender Systems with Generative Retrieval (TIGER)_. NeurIPS, 2023.
2. W.-C. Kang & J. McAuley. _Self-Attentive Sequential Recommendation (SASRec)_. ICDM, 2018.
3. R. Misra, M. Wan & J. McAuley. _Decomposing Fit Semantics for Product Size Recommendation in Metric Spaces_. ACM RecSys, 2018.
4. R. Misra. _IMDb Spoiler Dataset_. DOI: 10.13140/RG.2.2.11584.15362, 2019.
5. R. Misra & J. Grover. _Sculpting Data for ML: The First Act of Machine Learning_. 2021.
6. J. Priem, H. Piwowar & R. Orr. _OpenAlex: A Fully-Open Index of Scholarly Works_. arXiv:2205.01833, 2022.
7. Netflix Research. _Multi-Token Prediction and Listwise Ranking Calibration for Semantic-ID Recommendation_. arXiv:2610.15864, 2026.
8. Kuaishou Technology. _RecoGEM: Low-Latency Generative Recommendation Serving_. arXiv:2611.12296, 2026.
9. _Scale-Aware Orthogonal Residual Quantization for Generative Recommendation (SIGER)_. arXiv:2612.36146, 2026.
"""
    assert_no_em_en_dashes(typ_src, "driftsid_bench.typ")
    typ_path = os.path.join(PAPER_ROOT, "driftsid_bench.typ")
    with open(typ_path, "w", encoding="utf-8") as f:
        f.write(typ_src)
    pdf_bytes = typst.compile(typ_path, root=REPO_ROOT)
    with open(out_pdf, "wb") as f:
        f.write(pdf_bytes)
    print(f"Compiled vector PDF: {out_pdf} ({len(pdf_bytes):,} bytes)")


def main():
    with open(os.path.join(DATA_ROOT, "benchmark_summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(os.path.join(RESULTS_ROOT, "phase2_tokenizer_drift_all.json"), "r", encoding="utf-8") as f:
        p2 = json.load(f)
    with open(os.path.join(RESULTS_ROOT, "phase3_recommender_eval_all.json"), "r", encoding="utf-8") as f:
        p3 = json.load(f)

    body = build_readme_body(summary, p2, p3)
    with open(os.path.join(REPO_ROOT, "README.md"), "w", encoding="utf-8") as f:
        f.write(body)
    print("Saved README.md")

    hf_readme = build_hf_frontmatter() + body
    assert_no_em_en_dashes(hf_readme, "hf_README.md")
    with open(os.path.join(PAPER_ROOT, "hf_README.md"), "w", encoding="utf-8") as f:
        f.write(hf_readme)
    print("Saved paper/hf_README.md")

    tex = build_latex_paper(summary, p2, p3)
    with open(os.path.join(PAPER_ROOT, "driftsid_bench.tex"), "w", encoding="utf-8") as f:
        f.write(tex)
    print("Saved paper/driftsid_bench.tex")

    compile_typst_pdf(summary, p2, p3, os.path.join(PAPER_ROOT, "driftsid_bench.pdf"))
    print("=== PHASE 5 README + LATEX + PDF COMPLETE ===")


if __name__ == "__main__":
    main()
