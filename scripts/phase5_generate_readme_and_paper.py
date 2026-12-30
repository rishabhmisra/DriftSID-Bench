"""
Phase 5 (v3 - Zero-Defect Markdown, Authoritative ZLab LaTeX Vector PDF, & Website Hub Generator):
Generates from 100% real empirical JSON outputs:
  1. README.md                (GitHub-optimized, pipe-safe, math-parser-safe, column-winner bolding)
  2. paper/hf_README.md       (Hugging Face 30-config Dataset Card with canonical resolve URLs & zero raw $)
  3. paper/driftsid_bench.tex (Authoritative NeurIPS/ZLab/arXiv LaTeX manuscript with MAE booktabs & 17 verified citations)
  4. paper/driftsid_bench.pdf (Compiled directly from driftsid_bench.tex via Tectonic TeX Live engine)
  5. Optional website sync (--website-dir) writing datasets/driftsid-bench.md with .svg figures & .dataset-empirical-table
"""
import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parents[1])
DATA_ROOT = os.path.join(REPO_ROOT, "data")
RESULTS_ROOT = os.path.join(REPO_ROOT, "results")
PAPER_ROOT = os.path.join(REPO_ROOT, "paper")
os.makedirs(PAPER_ROOT, exist_ok=True)

DOMAINS = ("fashion", "media", "knowledge")
MODELS = ("SASRec", "Dense-SASRec", "TIGER-RQ", "SIGER-SRQ", "MTP-Rank", "Hybrid-CollabSID")
TOKENIZERS = (
    ("rq_kmeans", "RQ-KMeans"),
    ("rq_vae", "RQ-VAE (λ=1)"),
    ("srq_vae", "SRQ-VAE (SIGER)"),
    ("hybrid_sid", "Hybrid-CollabSID"),
)

BANNED_WORDS = (
    "delve", "underscore", "tapestry", "testament", "realm", "landscape",
    "pivotal", "showcase", "game-changer", "double-edged sword",
    "groundbreaking", "revolutionary", "novel",
)


def audit_text_hygiene(text: str, label: str):
    if "\u2014" in text or "\u2013" in text:
        raise ValueError(f"Forbidden Unicode em/en-dash in {label}!")
    # Strip verbatim bibliography block before checking prose lexicon so real published paper titles stay intact
    prose_only = text.split("\\begin{thebibliography}")[0]
    if label.endswith(".tex") and ("---" in prose_only or "--" in prose_only):
        for idx, line in enumerate(prose_only.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("%"):
                continue
            if "---" in stripped or "--" in stripped:
                raise ValueError(f"Forbidden LaTeX/prose dash on line {idx} of {label}: {line}")
    low = prose_only.lower()
    for bw in BANNED_WORDS:
        if bw in low:
            raise ValueError(f"Forbidden AI-slop/self-praise word '{bw}' found in {label}!")
    if "** " in text:
        for idx, line in enumerate(text.splitlines(), 1):
            if "** " in line and not line.lstrip().startswith("* "):
                parts = line.split("**")
                for bi in range(1, len(parts), 2):
                    if parts[bi].startswith(" "):
                        raise ValueError(f"Broken CommonMark bold '** ' on line {idx} of {label}: {line}")


def best_mask(values, lower_is_better=False, tol=1e-9):
    """Return boolean list marking column winner(s), ignoring None."""
    valid = [v for v in values if v is not None]
    if not valid:
        return [False] * len(values)
    target = min(valid) if lower_is_better else max(valid)
    return [(v is not None and abs(v - target) <= tol) for v in values]


def fmt_md(txt: str, is_win: bool) -> str:
    return f"**{txt}**" if is_win else txt


def fmt_html(txt: str, is_win: bool) -> str:
    return f"<strong>{txt}</strong>" if is_win else txt


def fmt_tex(txt: str, is_win: bool) -> str:
    return f"\\textbf{{{txt}}}" if is_win else txt


def fmt_typ(txt: str, is_win: bool) -> str:
    return f"*{txt}*" if is_win else txt


def build_markdown_readme(summary: dict, p2: dict, p3: dict, t8: dict, for_hf: bool = False) -> str:
    tot_users = sum(summary[d]["users"] for d in DOMAINS)
    tot_items = sum(summary[d]["items_total"] for d in DOMAINS)
    tot_post = sum(summary[d]["items_post_cutoff_T5_T12"] for d in DOMAINS)
    tot_inter = sum(summary[d]["interactions_total"] for d in DOMAINS)
    tot_day0 = sum(summary[d]["eval_cohort_counts"].get("day0_cold", 0) for d in DOMAINS)
    churn_pct = 100.0 * tot_post / tot_items

    hf_base = "https://huggingface.co/datasets/rishabhmisra/driftsid-bench/resolve/main"
    fig1_url = f"{hf_base}/figures/fig1_codebook_drift.png" if for_hf else "figures/fig1_codebook_drift.png"
    fig2_url = f"{hf_base}/figures/fig2_head_vs_cold_pareto.png" if for_hf else "figures/fig2_head_vs_cold_pareto.png"
    fig3_url = f"{hf_base}/figures/fig3_orthogonality_and_latency.png" if for_hf else "figures/fig3_orthogonality_and_latency.png"
    pdf_url = f"{hf_base}/paper/driftsid_bench.pdf" if for_hf else "paper/driftsid_bench.pdf"
    croissant_url = f"{hf_base}/croissant.json" if for_hf else "croissant.json"

    lines = [
        "# DriftSID-Bench: Longitudinal Benchmark for Semantic-ID Codebook Drift & Generative Recommendation",
        "",
        "[![arXiv](https://img.shields.io/badge/arXiv-2612.42339-b31b1b.svg)](https://arxiv.org/abs/2612.42339)",
        "",
        (
            f"**arXiv Paper:** [arXiv:2612.42339](https://arxiv.org/abs/2612.42339) ([PDF](https://arxiv.org/pdf/2612.42339)) · "
            f"**Benchmark Hub:** [rishabhmisra.github.io/datasets/driftsid-bench](https://rishabhmisra.github.io/datasets/driftsid-bench/) · "
            f"**Interactive 3D Lab:** [semantic-id-explainer](https://rishabhmisra.github.io/labs/semantic-id-explainer/) · "
            f"**Hugging Face:** [rishabhmisra/driftsid-bench](https://huggingface.co/datasets/rishabhmisra/driftsid-bench) · "
            f"**Kaggle:** [rmisra/driftsid-bench](https://www.kaggle.com/datasets/rmisra/driftsid-bench) · "
            f"**Croissant 1.0:** [croissant.json]({croissant_url}) · "
            f"**Newsletter:** [Sculpting Intelligence by Afterdays](https://byafterdays.substack.com)"
        ),
        "",
        (
            f"**DriftSID-Bench** is an open-source, strictly causal 12-window longitudinal benchmark "
            f"({tot_inter:,} chronological interactions, {tot_users:,} users, {tot_items:,} catalog items, "
            f"{churn_pct:.1f}% post-cutoff catalog arrival, and {tot_day0:,} Day-0 cold-start evaluation events) "
            f"built to measure three production failure modes hidden by static leave-last-one-out RecSys splits:"
        ),
        "",
        "1. **Semantic-ID codebook collision drift (T4 → T12):** Published generative recommender evaluations fit an RQ-VAE codebook across 100% of the multi-year catalog prior to interaction splitting, leaking future item distributions. DriftSID-Bench freezes tokenizers strictly at chronological window `T4` (with periodic `T8` refit checkpoints) and tracks out-of-distribution reconstruction MSE, inter-level residual coupling `|cos(e_l, r_l+1)|`, and cumulative Semantic-ID leaf collisions across `T5..T12`.",
        "2. **Codebook-mutation breakage vs. lifecycle refresh:** Refitting a Semantic-ID codebook at `T8` mutates >99% of exact 3-level item tuples, collapsing downstream recall unless the sequential recommender is jointly retrained. DriftSID-Bench isolates codebook staleness from recommender weight staleness.",
        "3. **The head-memorization, Day-0 cold-start, and decode-latency trade-off:** Benchmarks atomic IDs (`SASRec`), continuous semantic retrieval (`Dense-SASRec`), 3-step GPU Trie Beam Search (`TIGER-RQ`, `SIGER-SRQ`, `Hybrid-CollabSID`), and 1-pass parallel Multi-Token Prediction calibrated with joint listwise ranking loss (`MTP-Rank`) across 3 seeds and paired bootstrap confidence intervals.",
        "",
        "## Quickstart",
        "",
        "```python",
        "from datasets import load_dataset",
        "",
        "inter = load_dataset('rishabhmisra/driftsid-bench', 'fashion_interactions', split='train')",
        "items = load_dataset('rishabhmisra/driftsid-bench', 'fashion_items', split='train')",
        "sids  = load_dataset('rishabhmisra/driftsid-bench', 'fashion_sids_srq_vae_frozenT4', split='train')",
        "print(len(inter), len(items), sids[0])",
        "```",
        "",
        "Reproduce embeddings, tokenizers, 3-seed recommender benchmarks, vector plots, and paper PDF locally:",
        "",
        "```bash",
        "git clone https://github.com/rishabhmisra/DriftSID-Bench.git",
        "cd DriftSID-Bench",
        "pip install -e '.[train,embeddings,plots]'",
        "",
        "# Pre-built zero-leakage splits ship in data/; re-run from raw corpora via:",
        "# python3 scripts/phase1_build_splits.py --raw-dir /path/to/raw_data",
        "python3 scripts/phase2_embeddings_and_tokenizers.py",
        "python3 scripts/phase3_train_and_eval_recommenders.py",
        "python3 scripts/phase4_generate_plots_and_croissant.py",
        "python3 scripts/phase5_generate_readme_and_paper.py",
        "```",
        "",
        f"![Semantic-ID codebook collision drift across 12 chronological windows]({fig1_url})",
        "",
        "## 1. Longitudinal Corpus Overview (100% Permissive CC BY 4.0 / CC0-1.0)",
        "",
        "Every domain enforces timestamp-atomic 12-window splits (`max(ts in T_k) < min(ts in T_k+1)`), launch-day item descriptions free of future reviews or active-user target leakage, and strict past history (`tau < t`) in both training and evaluation:",
        "",
        "| Domain | Source (license) | Span | Users | Items (post-T4 churn) | Interactions | Day-0 cold eval |",
        "|---|---|---|---:|---:|---:|---:|",
    ]

    dom_meta = {
        "fashion": ("RentTheRunway (CC BY 4.0)", "2011-2018"),
        "media": ("IMDb releases (CC BY 4.0)", "1998-2018"),
        "knowledge": ("OpenAlex AI (CC0-1.0)", "2019-2026"),
    }
    for d in DOMAINS:
        s = summary[d]
        src, span = dom_meta[d]
        post_pct = 100.0 * s["items_post_cutoff_T5_T12"] / s["items_total"]
        lines.append(
            f"| `{d}` | {src} | {span} | {s['users']:,} | "
            f"{s['items_total']:,} ({post_pct:.1f}%) | {s['interactions_total']:,} | "
            f"{s['eval_cohort_counts']['day0_cold']:,} |"
        )
    lines.append(
        f"| **Total** | **3 longitudinal domains** | **1998-2026** | **{tot_users:,}** | "
        f"**{tot_items:,} ({churn_pct:.1f}%)** | **{tot_inter:,}** | **{tot_day0:,}** |"
    )
    lines.extend([
        "",
        "- **`fashion` (category expansion):** Pre-cutoff inventory (`T1-T4`) centers on formal event rentals (`dress`, `gown`, `sheath`), whereas `T9-T12` captures everyday workwear subscription inventory (`top`, `sweater`), driving 65.1% post-cutoff catalog turnover.",
        "- **`media` (release waves):** Two decades of cinema shifting from comedy-led back-catalog mixes toward franchise action/sci-fi releases (36.2% post-cutoff catalog arrival).",
        "- **`knowledge` (AI research topic shift, 2019-2026):** Pre-cutoff works (2019-2021) focus on domain adaptation, privacy-preserving ML, and GNNs, while `T9-T12` (2024-2026) shifts into LLM reasoning, robotics RL, and AI safety (`cited_pub_date < citing_pub_date` enforced).",
        "",
        "## 2. Tokenizer Codebook Drift (T4 → T12)",
        "",
        "Codebook sizes `K ∈ {16, 24}` with `L = 3` levels match industrial `N / K³ ≈ 0.38 - 0.40` catalog load factors under identical causal pre-cutoff centering:",
        "",
        "| Domain | Tokenizer | T4 coll. | T12 frozen | Drift (Δ pp) | T12 refit T8 | &#124;cos(e<sub>l</sub>, r<sub>l+1</sub>)&#124; | OOD MSE |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])

    for d in DOMAINS:
        k_val = p2[d]["codebook_k"]
        f_list = [p2[d]["methods"][f"{tk}_frozenT4"] for tk, _ in TOKENIZERS]
        r_list = [p2[d]["methods"][f"{tk}_refitT8"] for tk, _ in TOKENIZERS]

        w_t4 = best_mask([round(x["t4_collision_pct"], 2) for x in f_list], lower_is_better=True)
        w_t12 = best_mask([round(x["t12_collision_pct"], 2) for x in f_list], lower_is_better=True)
        w_dr = best_mask([round(x["collision_drift_delta_pp"], 2) for x in f_list], lower_is_better=True)
        w_r8 = best_mask([round(x["t12_collision_pct"], 2) for x in r_list], lower_is_better=True)
        w_or = best_mask([round(x["mean_abs_cos_orth_all"], 4) if x["mean_abs_cos_orth_all"] is not None else None for x in f_list], lower_is_better=True)
        w_ms = best_mask([round(x["mse_drift_ratio"], 2) if x["mse_drift_ratio"] is not None else None for x in f_list], lower_is_better=True)

        for i, (_, tlbl) in enumerate(TOKENIZERS):
            f, r = f_list[i], r_list[i]
            d_lbl = f"`{d}` (K={k_val})" if i == 0 else f"`{d}`"
            s_t4 = f"{f['t4_collision_pct']:.2f}%"
            s_t12 = f"{f['t12_collision_pct']:.2f}%"
            s_dr = f"+{f['collision_drift_delta_pp']:.2f}"
            s_r8 = f"{r['t12_collision_pct']:.2f}%"
            orth_txt = fmt_md(f"{f['mean_abs_cos_orth_all']:.4f}", w_or[i]) if f["mean_abs_cos_orth_all"] is not None else "N/A"
            mse_txt = fmt_md(f"{f['mse_drift_ratio']:.2f}x", w_ms[i]) if f["mse_drift_ratio"] is not None else "N/A"
            lines.append(
                f"| {d_lbl} | {tlbl} | "
                f"{fmt_md(s_t4, w_t4[i])} | "
                f"{fmt_md(s_t12, w_t12[i])} | "
                f"{fmt_md(s_dr, w_dr[i])} | "
                f"{fmt_md(s_r8, w_r8[i])} | "
                f"{orth_txt} | {mse_txt} |"
            )

    lines.extend([
        "",
        "## 3. Sequential Recommenders Across Causal Windows T5..T12 (3-Seed Mean ± Std, ×100)",
        "",
        "All models use matched 2-layer causal Transformers (`d_model = 128`, `4` heads, history length `16`) trained on strict-past `T1..T4` prefixes and evaluated on full `T5..T12` test splits (24K stratified queries on `media`) over 3 seeds (`42, 43, 44`). Metrics are scaled `×100`:",
        "",
        "| Domain | Model | All N@10 | Head N@10 | Warm N@10 | Day-0 R@10 | Day-0 leaf | P99 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])

    for d in DOMAINS:
        m_list = [p3[d][mn] for mn in MODELS]
        w_all = best_mask([round(100 * x["cohorts"]["overall"]["ndcg10"], 2) for x in m_list])
        w_hd = best_mask([round(100 * x["cohorts"]["head_repeat"]["ndcg10"], 2) for x in m_list])
        w_wm = best_mask([round(100 * x["cohorts"]["recent_warm"]["ndcg10"], 2) for x in m_list])
        w_d0 = best_mask([round(100 * x["cohorts"]["day0_cold"]["recall10"], 2) for x in m_list])
        w_lf = best_mask([round(100 * x["cohorts"]["day0_cold"]["leaf_hit10"], 2) for x in m_list])
        w_lt = best_mask([round(x["latency_p99_ms"], 2) for x in m_list], lower_is_better=True)

        for i, mn in enumerate(MODELS):
            r = m_list[i]
            c = r["cohorts"]
            d_lbl = f"`{d}`"
            all_s = f"{100*c['overall']['ndcg10']:.2f} ± {100*c['overall']['ndcg10_std']:.2f}"
            hd_s = f"{100*c['head_repeat']['ndcg10']:.2f}"
            wm_s = f"{100*c['recent_warm']['ndcg10']:.2f}"
            d0_s = f"{100*c['day0_cold']['recall10']:.2f} ± {100*c['day0_cold']['recall10_std']:.2f}"
            lf_s = f"{100*c['day0_cold']['leaf_hit10']:.2f}"
            lt_s = f"{r['latency_p99_ms']:.2f}"
            lines.append(
                f"| {d_lbl} | {mn} | "
                f"{fmt_md(all_s, w_all[i])} | "
                f"{fmt_md(hd_s, w_hd[i])} | "
                f"{fmt_md(wm_s, w_wm[i])} | "
                f"{fmt_md(d0_s, w_d0[i])} | "
                f"{fmt_md(lf_s, w_lf[i])} | "
                f"{fmt_md(lt_s, w_lt[i])} |"
            )

    lines.extend([
        "",
        f"![Head-repeat memorization vs Day-0 cold-start Pareto frontier]({fig2_url})",
        "",
        "## 4. Downstream T8 Codebook-Mutation vs. Joint Lifecycle Refresh (T9..T12 Overall NDCG@10 ×100)",
        "",
        "| Domain | Model | Frozen T4 code + frozen model | Refit T8 code + frozen model (mutation) | Frozen T4 code + retrain T8 | Refit T8 code + retrain T8 |",
        "|---|---|---:|---:|---:|---:|",
    ])

    reg_keys = (
        "frozenT4_code_frozenT4_model",
        "refitT8_code_frozenT4_model",
        "frozenT4_code_retrainT8_model",
        "refitT8_code_retrainT8_model",
    )
    for d in DOMAINS:
        for ml in ("SIGER-SRQ", "Hybrid-CollabSID"):
            reg = t8[d][ml]
            vals = [round(100 * reg[rk]["overall_ndcg10"], 2) for rk in reg_keys]
            wins = best_mask(vals)
            cells = [fmt_md(f"{v:.2f}", w) for v, w in zip(vals, wins)]
            lines.append(f"| `{d}` | {ml} | {' | '.join(cells)} |")

    lines.extend([
        "",
        f"![Residual coupling, T8 codebook mutation, and P99 decode latency]({fig3_url})",
        "",
        "## 5. Limitations, Licensing & Citation",
        "",
        "- **Scope & limitations:** Catalog scales (`1.6K-5.5K` items/domain) pair proportionally with codebooks `K ∈ {16, 24}` (`N / K³ ≈ 0.39`) for fast single-GPU reproducibility rather than billion-parameter LLM checkpoints. OpenAlex quarterly sampling sorts by cumulative citations (introducing citation survivorship bias in earlier windows), and all user IDs are pseudonymized keys with zero PII.",
        "- **License:** Code and evaluation harness under **MIT**; curated splits, precomputed `BAAI/bge-small-en-v1.5` embeddings, and reference SIDs under **CC BY 4.0** (upstream: RentTheRunway `CC BY 4.0`, IMDb academic release `CC BY 4.0`, OpenAlex `CC0-1.0`).",
        "",
        "```bibtex",
        "@article{misra2026driftsidbench,",
        "  title={DriftSID-Bench: Measuring Semantic-ID Codebook Drift, Head-vs-Cold Trade-Offs,",
        "         and Serving Physics in Generative Recommendation},",
        "  author={Misra, Rishabh},",
        "  journal={arXiv preprint arXiv:2612.42339},",
        "  year={2026},",
        "  eprint={2612.42339},",
        "  archivePrefix={arXiv},",
        "  primaryClass={cs.IR},",
        "  doi={10.48550/arXiv.2612.42339},",
        "  url={https://arxiv.org/abs/2612.42339}",
        "}",
        "```",
        "",
    ])
    out = "\n".join(lines)
    audit_text_hygiene(out, "hf_README.md" if for_hf else "README.md")
    return out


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
        "  - arxiv:2612.42339",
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
    for dom in DOMAINS:
        base_tables = [
            ("interactions", "interactions.parquet"),
            ("items", "items.parquet"),
        ]
        sid_tables = [
            (f"sids_{m}_{reg}", f"sids_{m}_{reg}.parquet")
            for m in ("rq_kmeans", "rq_vae", "srq_vae", "hybrid_sid")
            for reg in ("frozenT4", "refitT8")
        ]
        for sub, fname in base_tables + sid_tables:
            lines.extend([
                f"  - config_name: {dom}_{sub}",
                "    data_files:",
                "      - split: train",
                f"        path: data/{dom}/{fname}",
            ])
    lines.append("---")
    lines.append("")
    return "\n".join(lines)


def build_website_markdown(p2: dict, p3: dict, t8: dict) -> str:
    """Build datasets/driftsid-bench.md using vector .svg figures and mobile-safe .dataset-empirical-table."""
    tok_rows = []
    for d in DOMAINS:
        k_val = p2[d]["codebook_k"]
        f_list = [p2[d]["methods"][f"{tk}_frozenT4"] for tk, _ in TOKENIZERS]
        r_list = [p2[d]["methods"][f"{tk}_refitT8"] for tk, _ in TOKENIZERS]
        w_t4 = best_mask([round(x["t4_collision_pct"], 2) for x in f_list], True)
        w_t12 = best_mask([round(x["t12_collision_pct"], 2) for x in f_list], True)
        w_dr = best_mask([round(x["collision_drift_delta_pp"], 2) for x in f_list], True)
        w_r8 = best_mask([round(x["t12_collision_pct"], 2) for x in r_list], True)
        w_or = best_mask([round(x["mean_abs_cos_orth_all"], 4) if x["mean_abs_cos_orth_all"] is not None else None for x in f_list], True)
        w_ms = best_mask([round(x["mse_drift_ratio"], 2) if x["mse_drift_ratio"] is not None else None for x in f_list], True)

        for i, (_, tlbl) in enumerate(TOKENIZERS):
            f, r = f_list[i], r_list[i]
            tr_cls = ' class="domain-group-end"' if i == len(TOKENIZERS) - 1 else ""
            d_cell = f"<code>{d}</code> (K={k_val})" if i == 0 else ""
            s_t4 = f"{f['t4_collision_pct']:.2f}%"
            s_t12 = f"{f['t12_collision_pct']:.2f}%"
            s_dr = f"+{f['collision_drift_delta_pp']:.2f}"
            s_r8 = f"{r['t12_collision_pct']:.2f}%"
            orth_c = fmt_html(f"{f['mean_abs_cos_orth_all']:.4f}", w_or[i]) if f["mean_abs_cos_orth_all"] is not None else "N/A"
            mse_c = fmt_html(f"{f['mse_drift_ratio']:.2f}x", w_ms[i]) if f["mse_drift_ratio"] is not None else "N/A"
            tok_rows.append(
                f"        <tr{tr_cls}><th scope=\"row\">{d_cell}</th><td>{tlbl}</td>"
                f"<td>{fmt_html(s_t4, w_t4[i])}</td>"
                f"<td>{fmt_html(s_t12, w_t12[i])}</td>"
                f"<td>{fmt_html(s_dr, w_dr[i])}</td>"
                f"<td>{fmt_html(s_r8, w_r8[i])}</td>"
                f"<td>{orth_c}</td><td>{mse_c}</td></tr>"
            )

    rec_rows = []
    for d in DOMAINS:
        m_list = [p3[d][mn] for mn in MODELS]
        w_all = best_mask([round(100 * x["cohorts"]["overall"]["ndcg10"], 2) for x in m_list])
        w_hd = best_mask([round(100 * x["cohorts"]["head_repeat"]["ndcg10"], 2) for x in m_list])
        w_wm = best_mask([round(100 * x["cohorts"]["recent_warm"]["ndcg10"], 2) for x in m_list])
        w_d0 = best_mask([round(100 * x["cohorts"]["day0_cold"]["recall10"], 2) for x in m_list])
        w_lf = best_mask([round(100 * x["cohorts"]["day0_cold"]["leaf_hit10"], 2) for x in m_list])
        w_lt = best_mask([round(x["latency_p99_ms"], 2) for x in m_list], True)

        for i, mn in enumerate(MODELS):
            r = m_list[i]
            c = r["cohorts"]
            tr_cls = ' class="domain-group-end"' if i == len(MODELS) - 1 else ""
            d_cell = f"<code>{d}</code>" if i == 0 else ""
            all_s = f"{100*c['overall']['ndcg10']:.2f} &plusmn; {100*c['overall']['ndcg10_std']:.2f}"
            hd_s = f"{100*c['head_repeat']['ndcg10']:.2f}"
            wm_s = f"{100*c['recent_warm']['ndcg10']:.2f}"
            d0_s = f"{100*c['day0_cold']['recall10']:.2f} &plusmn; {100*c['day0_cold']['recall10_std']:.2f}"
            lf_s = f"{100*c['day0_cold']['leaf_hit10']:.2f}"
            lt_s = f"{r['latency_p99_ms']:.2f} ms"
            rec_rows.append(
                f"        <tr{tr_cls}><th scope=\"row\">{d_cell}</th><td>{mn}</td>"
                f"<td>{fmt_html(all_s, w_all[i])}</td>"
                f"<td>{fmt_html(hd_s, w_hd[i])}</td>"
                f"<td>{fmt_html(wm_s, w_wm[i])}</td>"
                f"<td>{fmt_html(d0_s, w_d0[i])}</td>"
                f"<td>{fmt_html(lf_s, w_lf[i])}</td>"
                f"<td>{fmt_html(lt_s, w_lt[i])}</td></tr>"
            )

    md = f"""---
layout: dataset
dataset_slug: driftsid-bench
title: "DriftSID-Bench: Longitudinal Semantic-ID & Generative Recommendation Benchmark"
description: "Open-source 3-domain, 12-window causal benchmark (400K interactions, 23K users, 12.3K items, 57% catalog churn) for Semantic-ID codebook drift and cold-start generative recommendation."
permalink: /datasets/driftsid-bench/
last_modified_at: 2026-12-25
---

<div class="section-heading-row dataset-spec-heading">
  <h2 id="empiricalHeading" class="section-kicker">Reference Empirical Benchmarks (3-Seed Mean &plusmn; Std, Apple M2 Pro MPS)</h2>
  <span class="dataset-spec-badge">4 Tokenizers · 6 Models · Zero Leakage</span>
</div>

<div class="dataset-schema-card">
  <div class="dataset-card-toolbar">
    <div class="dataset-toolbar-left">
      <h3 class="dataset-toolbar-title">1. Longitudinal Codebook Collision Drift (T4 Freeze vs. Periodic T8 Refit)</h3>
      <span class="dataset-toolbar-meta">K &isin; {{16, 24}}, L = 3 · Load factor N / K&sup3; &approx; 0.39</span>
    </div>
  </div>
  <figure class="dataset-figure-panel">
    <img src="{{{{ site.baseurl }}}}/images/datasets/driftsid-bench/fig1_codebook_drift.svg" alt="Cumulative Semantic-ID codebook collision drift from T4 to T12 across Fashion, Media, and Knowledge domains" width="1520" height="435" loading="lazy" decoding="async">
    <figcaption>Scale-aware orthogonal quantization (<code>SRQ-VAE / SIGER</code>) maintains the lowest cumulative collision trajectory across all three domains and remains close to a periodic <code>T8</code> refit, whereas static collaborative Level-3 codes (<code>Hybrid-CollabSID</code>) require periodic refitting to avoid cold-item clustering.</figcaption>
  </figure>
  <div tabindex="0" role="region" aria-label="Tokenizer drift metrics across Fashion, Media, and Knowledge" class="dataset-table-wrap">
    <table class="dataset-empirical-table">
      <caption class="visually-hidden">Tokenizer codebook collision drift, residual coupling, and OOD reconstruction MSE across Fashion, Media, and Knowledge domains</caption>
      <thead>
        <tr>
          <th scope="col">Domain</th>
          <th scope="col">Tokenizer</th>
          <th scope="col">T4 coll.</th>
          <th scope="col">T12 frozen</th>
          <th scope="col">Drift (&Delta; pp)</th>
          <th scope="col">T12 refit T8</th>
          <th scope="col">|cos(e<sub>l</sub>, r<sub>l+1</sub>)|</th>
          <th scope="col">OOD MSE</th>
        </tr>
      </thead>
      <tbody>
{chr(10).join(tok_rows)}
      </tbody>
    </table>
  </div>
</div>

<div class="dataset-schema-card">
  <div class="dataset-card-toolbar">
    <div class="dataset-toolbar-left">
      <h3 class="dataset-toolbar-title">2. Head-Memorization vs. Day-0 Cold-Start Pareto Frontier (T5..T12, &times;100)</h3>
      <span class="dataset-toolbar-meta">d_model = 128 · 2 layers · Beam B = 16 · 3 seeds (42, 43, 44)</span>
    </div>
  </div>
  <figure class="dataset-figure-panel">
    <img src="{{{{ site.baseurl }}}}/images/datasets/driftsid-bench/fig2_head_vs_cold_pareto.svg" alt="Head-repeat NDCG@10 versus Day-0 cold Recall@10 Pareto frontier across six reference recommenders" width="1540" height="435" loading="lazy" decoding="async">
    <figcaption>Three-seed Pareto frontier comparing atomic IDs (<code>SASRec</code>), continuous semantic retrieval (<code>Dense-SASRec</code>), 3-step GPU Trie Beam Search (<code>TIGER-RQ</code>, <code>SIGER-SRQ</code>, <code>Hybrid-CollabSID</code>), and 1-pass parallel Multi-Token Prediction (<code>MTP-Rank</code>).</figcaption>
  </figure>
  <figure class="dataset-figure-panel">
    <img src="{{{{ site.baseurl }}}}/images/datasets/driftsid-bench/fig3_orthogonality_and_latency.svg" alt="Residual coupling reduction, T8 codebook-mutation breakage versus joint refresh, and warmed-up single-query P99 decode latency" width="1540" height="425" loading="lazy" decoding="async">
    <figcaption>(a) Scale-aware projection eliminates inter-level residual coupling; (b) refitting a codebook at <code>T8</code> without retraining the downstream recommender collapses accuracy due to token-ID mutation; (c) warmed-up single-query P99 decode latency on Apple M2 Pro <code>MPS</code>.</figcaption>
  </figure>
  <div tabindex="0" role="region" aria-label="Sequential recommender results across Fashion, Media, and Knowledge" class="dataset-table-wrap">
    <table class="dataset-empirical-table">
      <caption class="visually-hidden">Three-seed stratified sequential recommender metrics (x100) and P99 decode latency across Fashion, Media, and Knowledge domains</caption>
      <thead>
        <tr>
          <th scope="col">Domain</th>
          <th scope="col">Model</th>
          <th scope="col">All N@10 (&times;100)</th>
          <th scope="col">Head N@10</th>
          <th scope="col">Warm N@10</th>
          <th scope="col">Day-0 R@10 (&times;100)</th>
          <th scope="col">Day-0 leaf</th>
          <th scope="col">P99 latency</th>
        </tr>
      </thead>
      <tbody>
{chr(10).join(rec_rows)}
      </tbody>
    </table>
  </div>
</div>
"""
    audit_text_hygiene(md, "datasets/driftsid-bench.md")
    return md


def build_latex_manuscript(summary: dict, p2: dict, p3: dict, t8: dict) -> str:
    """Build authoritative NeurIPS/ZLab/arXiv LaTeX (.tex) manuscript compiled directly to PDF via Tectonic."""
    tot_users = sum(summary[d]["users"] for d in DOMAINS)
    tot_items = sum(summary[d]["items_total"] for d in DOMAINS)
    tot_post = sum(summary[d]["items_post_cutoff_T5_T12"] for d in DOMAINS)
    tot_inter = sum(summary[d]["interactions_total"] for d in DOMAINS)
    tot_day0 = sum(summary[d]["eval_cohort_counts"].get("day0_cold", 0) for d in DOMAINS)
    tot_eval_queries = sum(p3[d]["SASRec"]["n_eval_queries"] for d in DOMAINS)
    churn_pct = 100.0 * tot_post / tot_items

    s_f, s_m, s_k = summary["fashion"], summary["media"], summary["knowledge"]
    f_pct = 100.0 * s_f["items_post_cutoff_T5_T12"] / s_f["items_total"]
    m_pct = 100.0 * s_m["items_post_cutoff_T5_T12"] / s_m["items_total"]
    k_pct = 100.0 * s_k["items_post_cutoff_T5_T12"] / s_k["items_total"]

    # Table 1 rows (Corpus Summary)
    tex_corpus_rows = [
        f"\\texttt{{fashion}} & 2011-18 & {s_f['users']:,} & {s_f['items_total']:,} & {f_pct:.1f}\\% & {s_f['interactions_total']:,} & {s_f['eval_cohort_counts']['day0_cold']:,} \\\\",
        f"\\texttt{{media}} & 1998-18 & {s_m['users']:,} & {s_m['items_total']:,} & {m_pct:.1f}\\% & {s_m['interactions_total']:,} & {s_m['eval_cohort_counts']['day0_cold']:,} \\\\",
        f"\\texttt{{knowledge}} & 2019-26 & {s_k['users']:,} & {s_k['items_total']:,} & {k_pct:.1f}\\% & {s_k['interactions_total']:,} & {s_k['eval_cohort_counts']['day0_cold']:,} \\\\",
        "\\midrule",
        f"total & 1998-26 & {tot_users:,} & {tot_items:,} & {churn_pct:.1f}\\% & {tot_inter:,} & {tot_day0:,} \\\\",
    ]

    # Table 2 rows (Tokenizer Drift)
    tex_tok_rows = []
    for d_idx, d in enumerate(DOMAINS):
        k_val = p2[d]["codebook_k"]
        f_list = [p2[d]["methods"][f"{tk}_frozenT4"] for tk, _ in TOKENIZERS]
        r_list = [p2[d]["methods"][f"{tk}_refitT8"] for tk, _ in TOKENIZERS]
        w_t4 = best_mask([round(x["t4_collision_pct"], 2) for x in f_list], True)
        w_t12 = best_mask([round(x["t12_collision_pct"], 2) for x in f_list], True)
        w_dr = best_mask([round(x["collision_drift_delta_pp"], 2) for x in f_list], True)
        w_r8 = best_mask([round(x["t12_collision_pct"], 2) for x in r_list], True)
        w_or = best_mask([round(x["mean_abs_cos_orth_all"], 4) if x["mean_abs_cos_orth_all"] is not None else None for x in f_list], True)
        w_ms = best_mask([round(x["mse_drift_ratio"], 2) if x["mse_drift_ratio"] is not None else None for x in f_list], True)

        for i, (tk, _) in enumerate(TOKENIZERS):
            f, r = f_list[i], r_list[i]
            lbl_tex = "RQ-VAE ($\\lambda=1$)" if tk == "rq_vae" else dict(TOKENIZERS)[tk]
            d_tex = f"\\texttt{{{d}}} ($K={k_val}$)" if i == 0 else ""

            s_t4_tex = f"{f['t4_collision_pct']:.2f}\\%"
            s_t12_tex = f"{f['t12_collision_pct']:.2f}\\%"
            s_dr_tex = f"+{f['collision_drift_delta_pp']:.2f}"
            s_r8_tex = f"{r['t12_collision_pct']:.2f}\\%"
            or_tex = fmt_tex(f"{f['mean_abs_cos_orth_all']:.4f}", w_or[i]) if f["mean_abs_cos_orth_all"] is not None else "N/A"
            ms_tex = fmt_tex(f"{f['mse_drift_ratio']:.2f}$\\times$", w_ms[i]) if f["mse_drift_ratio"] is not None else "N/A"
            tex_tok_rows.append(
                f"{d_tex} & {lbl_tex} & {fmt_tex(s_t4_tex, w_t4[i])} & "
                f"{fmt_tex(s_t12_tex, w_t12[i])} & "
                f"{fmt_tex(s_dr_tex, w_dr[i])} & "
                f"{fmt_tex(s_r8_tex, w_r8[i])} & {or_tex} & {ms_tex} \\\\"
            )
        if d_idx < len(DOMAINS) - 1:
            tex_tok_rows.append("\\midrule")

    # Table 3 rows (6 Recommenders, 3-seed mean ± std x100)
    tex_rec_rows = []
    for d_idx, d in enumerate(DOMAINS):
        m_list = [p3[d][mn] for mn in MODELS]
        w_all = best_mask([round(100 * x["cohorts"]["overall"]["ndcg10"], 2) for x in m_list])
        w_hd = best_mask([round(100 * x["cohorts"]["head_repeat"]["ndcg10"], 2) for x in m_list])
        w_wm = best_mask([round(100 * x["cohorts"]["recent_warm"]["ndcg10"], 2) for x in m_list])
        w_d0 = best_mask([round(100 * x["cohorts"]["day0_cold"]["recall10"], 2) for x in m_list])
        w_lf = best_mask([round(100 * x["cohorts"]["day0_cold"]["leaf_hit10"], 2) for x in m_list])
        w_lt = best_mask([round(x["latency_p99_ms"], 2) for x in m_list], True)

        for i, mn in enumerate(MODELS):
            r = m_list[i]
            c = r["cohorts"]
            d_tex = f"\\texttt{{{d}}}" if i == 0 else ""
            p_k = f"{round(r['params'] / 1000):,}K"
            all_tex = f"{100*c['overall']['ndcg10']:.2f}$\\pm${100*c['overall']['ndcg10_std']:.2f}"
            hd_s = f"{100*c['head_repeat']['ndcg10']:.2f}"
            wm_s = f"{100*c['recent_warm']['ndcg10']:.2f}"
            d0_tex = f"{100*c['day0_cold']['recall10']:.2f}$\\pm${100*c['day0_cold']['recall10_std']:.2f}"
            lf_s = f"{100*c['day0_cold']['leaf_hit10']:.2f}"
            lt_s = f"{r['latency_p99_ms']:.2f}"
            tex_rec_rows.append(
                f"{d_tex} & {mn} & {p_k} & {fmt_tex(all_tex, w_all[i])} & "
                f"{fmt_tex(hd_s, w_hd[i])} & "
                f"{fmt_tex(wm_s, w_wm[i])} & "
                f"{fmt_tex(d0_tex, w_d0[i])} & "
                f"{fmt_tex(lf_s, w_lf[i])} & "
                f"{fmt_tex(lt_s, w_lt[i])} \\\\"
            )
        if d_idx < len(DOMAINS) - 1:
            tex_rec_rows.append("\\midrule")

    # Table 4 rows (T8 Codebook-Mutation & Lifecycle Refresh: Overall NDCG@10 and Recall@10 x100)
    reg_keys = (
        "frozenT4_code_frozenT4_model",
        "refitT8_code_frozenT4_model",
        "frozenT4_code_retrainT8_model",
        "refitT8_code_retrainT8_model",
    )
    tex_t8_rows = []
    for d_idx, d in enumerate(DOMAINS):
        for i, ml in enumerate(("SIGER-SRQ", "Hybrid-CollabSID")):
            reg = t8[d][ml]
            n_vals = [round(100 * reg[rk]["overall_ndcg10"], 2) for rk in reg_keys]
            r_vals = [round(100 * reg[rk]["overall_recall10"], 2) for rk in reg_keys]
            n_wins = best_mask(n_vals)
            r_wins = best_mask(r_vals)
            d_tex = f"\\texttt{{{d}}}" if i == 0 else ""
            cn_tex = " & ".join(fmt_tex(f"{v:.2f}", w) for v, w in zip(n_vals, n_wins))
            cr_tex = " & ".join(fmt_tex(f"{v:.2f}", w) for v, w in zip(r_vals, r_wins))
            tex_t8_rows.append(f"{d_tex} & {ml} & {cn_tex} & {cr_tex} \\\\")
        if d_idx < len(DOMAINS) - 1:
            tex_t8_rows.append("\\midrule")

    tex = f"""\\documentclass[10pt,twocolumn]{{article}}
\\usepackage[T1]{{fontenc}}
\\usepackage[english]{{babel}}
\\lefthyphenmin=2
\\righthyphenmin=3
\\usepackage[margin=0.68in,top=0.70in,bottom=0.72in]{{geometry}}
\\setlength{{\\columnsep}}{{0.24in}}
\\raggedbottom

\\usepackage{{booktabs}}
\\usepackage{{array}}
\\usepackage{{amsmath,amssymb}}
\\usepackage{{graphicx}}
\\usepackage{{xcolor}}
\\usepackage{{caption}}
\\usepackage{{microtype}}
\\usepackage{{stfloats}}
\\usepackage{{placeins}}
\\usepackage{{enumitem}}
\\usepackage{{balance}}
\\usepackage{{xspace}}
\\usepackage{{url}}

\\graphicspath{{{{../figures/}}{{figures/}}{{./}}}}
\\captionsetup{{font=footnotesize,labelfont=bf,skip=4.5pt}}

\\definecolor{{citecolor}}{{HTML}}{{0071BC}}
\\definecolor{{linkcolor}}{{HTML}}{{ED1C24}}
\\usepackage[pagebackref=false,breaklinks=true,colorlinks,citecolor=citecolor,linkcolor=linkcolor,urlcolor=citecolor,bookmarks=false]{{hyperref}}
\\def\\UrlBreaks{{\\do\\/\\do-}}

\\newcommand{{\\bench}}{{DriftSID-Bench\\xspace}}
\\newcommand{{\\tablestyle}}[2]{{\\setlength{{\\tabcolsep}}{{#1}}\\renewcommand{{\\arraystretch}}{{#2}}\\centering\\footnotesize}}
\\renewcommand{{\\paragraph}}[1]{{\\vspace{{1.2mm}}\\noindent\\textbf{{#1}}}}
\\makeatletter
\\renewcommand{{\\section}}{{\\@startsection{{section}}{{1}}{{\\z@}}{{-2.6ex \\@plus -0.6ex \\@minus -0.2ex}}{{1.3ex \\@plus 0.2ex}}{{\\normalfont\\large\\bfseries\\raggedright}}}}
\\makeatother

\\renewcommand{{\\topfraction}}{{0.90}}
\\renewcommand{{\\bottomfraction}}{{0.85}}
\\renewcommand{{\\dbltopfraction}}{{0.90}}
\\renewcommand{{\\textfraction}}{{0.08}}
\\renewcommand{{\\floatpagefraction}}{{0.85}}
\\renewcommand{{\\dblfloatpagefraction}}{{0.85}}
\\setcounter{{topnumber}}{{3}}
\\setcounter{{bottomnumber}}{{2}}
\\setcounter{{totalnumber}}{{4}}
\\setcounter{{dbltopnumber}}{{2}}

\\begin{{document}}

\\twocolumn[
\\begin{{@twocolumnfalse}}
\\begin{{center}}
  {{\\LARGE\\bfseries DriftSID-Bench\\par}}
  \\vspace{{0.30em}}
  {{\\large\\normalfont Measuring Semantic-ID Codebook Drift, Head-vs-Cold Trade-Offs,\\\\[0.10em]
  and Serving Physics in Generative Recommendation\\par}}
  \\vspace{{0.68em}}
  {{\\normalsize\\bfseries Rishabh Misra\\par}}
  \\vspace{{0.18em}}
  {{\\small Afterdays LLC \\enspace $\\cdot$ \\enspace \\texttt{{rishabhmisra33@gmail.com}} \\enspace $\\cdot$ \\enspace \\href{{https://rishabhmisra.github.io/datasets/driftsid-bench/}}{{\\texttt{{rishabhmisra.github.io/datasets/driftsid-bench}}}}\\par}}
\\end{{center}}
\\vspace{{0.50em}}
\\begin{{list}}{{}}{{\\setlength{{\\leftmargin}}{{0.46in}}\\setlength{{\\rightmargin}}{{0.46in}}\\setlength{{\\topsep}}{{0pt}}\\setlength{{\\partopsep}}{{0pt}}\\setlength{{\\parsep}}{{0pt}}}}
\\item\\relax
{{\\centering\\normalsize\\bfseries Abstract\\par}}
\\vspace{{0.30em}}
\\small\\noindent
Generative recommender systems replace flat million-item embedding tables with compact $L$-token Semantic IDs (SIDs) obtained by residual quantization over pretrained content embeddings. Existing offline benchmarks share a methodological leak: the Semantic-ID tokenizer is fit across the entire multi-year catalog prior to leave-last-one-out splitting, exposing future item distributions and masking longitudinal codebook drift. We introduce \\bench, an open-source, strictly causal 12-window benchmark spanning {tot_inter:,} chronological interactions across {tot_users:,} users and {tot_items:,} items in three permissively licensed domains (\\texttt{{fashion}}, \\texttt{{media}}, and \\texttt{{knowledge}}), where {churn_pct:.1f}\\% of items arrive after the $T_4$ tokenizer freeze and generate {tot_day0:,} Day-0 cold-start evaluation events. Benchmarking four tokenizers and six sequential recommendation architectures across three random seeds yields four findings. First, scale-aware orthogonal projection (\\texttt{{SRQ-VAE}}) cuts inter-level residual coupling $|\\cos(e_l, r_{{l+1}})|$ by $1.9\\times$ to $6.7\\times$ relative to Euclidean \\texttt{{RQ-VAE}} and achieves the lowest frozen collision rate in every domain. Second, continuous dense retrieval (\\texttt{{Dense-SASRec}}) exceeds discrete Semantic-ID models on zero-shot Day-0 cold recall by $1.9\\times$ to $6.7\\times$ because leaf collisions bury cold arrivals behind warm incumbents, whereas prefix-decoded SIDs improve head-repeat memorization over dense retrieval by up to $2.1\\times$ while using 22\\% to 49\\% fewer parameters than dense and atomic-ID baselines. Third, single-pass Multi-Token Prediction calibrated with listwise ranking loss (\\texttt{{MTP-Rank}}) lowers single-query GPU P99 decode latency by $1.2\\times$ to $2.3\\times$ over pure-content 3-step prefix-trie beam search while leading pure-content discrete SID models on Day-0 recall. Fourth, refitting a codebook at $T_8$ mutates over 99\\% of historical tuples and degrades a frozen ranker by 12\\% to 92\\%, whereas retraining ranker weights over a frozen \\texttt{{SRQ-VAE}} codebook recovers up to 97\\% of a full joint re-index.
\\end{{list}}
\\vspace{{1.10em}}
\\end{{@twocolumnfalse}}
]

\\section{{Introduction}}
Industrial recommendation systems operate under constant catalog churn as seasonal apparel drops, streaming releases, and new research topics enter production. Generative retrieval models~\\cite{{tay2022dsi,rajput2023tiger}} map each item's launch-day content vector $x_i \\in \\mathbb{{R}}^d$ into an $L$-level discrete tuple $\\text{{SID}}(i) = (c_{{i,1}}, \\dots, c_{{i,L}}) \\in \\{{0, \\dots, K-1\\}}^L$ via Residual Quantized Variational Autoencoders (RQ-VAE)~\\cite{{oord2017vqvae,lee2022rqvae}}. At serving time, a causal Transformer decodes target Semantic IDs autoregressively over an active catalog prefix trie.

Despite rapid adoption across industrial ranking and retrieval stacks~\\cite{{singh2024better,oh2026netflix,yang2026recogem,xiao2027siger}}, public offline benchmarks fit the RQ-VAE codebook across 100\\% of the multi-year catalog prior to holding out each user's final interaction~\\cite{{ji2023leakage}}. That shortcut hides a core production constraint. Once a tokenizer is frozen at window $T_4$, it cannot rewrite historical token tuples during windows $T_5$ to $T_{{12}}$ without invalidating the downstream sequential model's token embeddings and forcing a full catalog re-index.

\\bench isolates this longitudinal deployment lifecycle through three experimental controls:
\\begin{{enumerate}}[leftmargin=1.35em,itemsep=2pt,topsep=3pt]
  \\item \\textbf{{Zero future-item and target-review leakage.}} Tokenizers, centering statistics, collaborative Singular Value Decomposition (SVD) subspaces, and sequential models fit exclusively on windows $T_1$ to $T_4$ under timestamp-atomic boundaries ($\\max(t \\in T_k) < \\min(t \\in T_{{k+1}})$). Launch-day item descriptions exclude future reviews and target-user biometrics~\\cite{{misra2021sculpting}}.
  \\item \\textbf{{Lifecycle-stratified causal evaluation.}} Every test query $(u, i^*, t)$ in $T_5$ to $T_{{12}}$ conditions strictly on past history ($\\tau < t$) over the cumulative eligible catalog $\\mathcal{{C}}_{{\\le w}}$, stratified into \\texttt{{head\\_repeat}} (top-10\\% pre-cutoff items), \\texttt{{torso}}, \\texttt{{recent\\_warm}} ($5 \\le \\text{{first\\_seen}} < w$), and zero-shot \\texttt{{day0\\_cold}} ($\\text{{first\\_seen}} = w$).
  \\item \\textbf{{Contention, vocabulary mutation, and serving physics.}} Codebook radices $K \\in \\{{16, 24\\}}$ ($L=3$) match industrial catalog load factors ($N / K^3 \\approx 0.39$), enabling direct measurement of leaf-collision tie-breaking, mid-stream $T_8$ vocabulary mutation, and single-query GPU decode latency.
\\end{{enumerate}}

\\begin{{table}}[!t]
\\tablestyle{{3.2pt}}{{1.10}}
\\begin{{tabular}}{{llrrrrr}}
\\toprule
domain & span & users & items & churn & events & Day-0 \\\\
\\midrule
{chr(10).join(tex_corpus_rows)}
\\bottomrule
\\end{{tabular}}
\\caption{{Longitudinal corpus summary across 12 timestamp-atomic windows ($T_1$ to $T_{{12}}$). Churn denotes catalog share arriving after the $T_4$ freeze ($T_5$ to $T_{{12}}$); Day-0 counts evaluation events in an item's arrival window.}}
\\label{{tab:corpus}}
\\end{{table}}

\\begin{{figure*}}[!t]
  \\centering
  \\includegraphics[width=0.98\\textwidth]{{fig1_codebook_drift.pdf}}
  \\caption{{Cumulative Semantic-ID collision rate $\\rho(T_k)$ from the $T_4$ freeze to $T_{{12}}$ (solid) versus a periodic $T_8$ codebook refit (dashed). Scale-aware orthogonal quantization (\\texttt{{SRQ-VAE}}) sustains the lowest frozen collision trajectory across all three domains and tracks close to a $T_8$ refit, whereas static collaborative Level-3 codes (\\texttt{{Hybrid-CollabSID}}) drift sharply without periodic refitting.}}
  \\label{{fig:drift}}
\\end{{figure*}}

\\begin{{table*}}[!b]
\\tablestyle{{6.8pt}}{{1.10}}
\\begin{{tabular}}{{llrrrrrr}}
\\toprule
domain & tokenizer & $T_4$ coll. & $T_{{12}}$ frozen & drift ($\\Delta$ pp) & $T_{{12}}$ refit $T_8$ & $|\\cos(e_l, r_{{l+1}})|$ & OOD MSE \\\\
\\midrule
{chr(10).join(tex_tok_rows)}
\\bottomrule
\\end{{tabular}}
\\caption{{Tokenizer codebook collision drift ($T_4 \\to T_{{12}}$), periodic $T_8$ refit collision rate, inter-level residual coupling $|\\cos(e_l, r_{{l+1}})|$, and out-of-distribution (OOD) to pre-cutoff reconstruction mean squared error (MSE) ratio under identical causal centering. Best result per domain in each column is bolded (\\texttt{{Hybrid-CollabSID}} marks 3-level semantic coupling and MSE as N/A because Level 3 quantizes collaborative SVD coordinates).}}
\\label{{tab:tokenizers}}
\\end{{table*}}

\\section{{Longitudinal Benchmark Corpora}}
Table~\\ref{{tab:corpus}} summarizes the three permissively licensed (\\texttt{{CC BY 4.0}} and \\texttt{{CC0-1.0}}) domains in \\bench. Each corpus is partitioned into 12 equal-interaction chronological windows with strict timestamp separation, and all splits ship with Croissant 1.0 metadata~\\cite{{akhtar2024croissant}}.

In \\texttt{{fashion}} (RentTheRunway~\\cite{{misra2018recsys}}, \\texttt{{CC BY 4.0}}), pre-cutoff inventory ($T_1$ to $T_4$) centers on formal evening rentals (dresses, gowns, and sheaths), whereas later windows ($T_9$ to $T_{{12}}$) expand into everyday subscription workwear (tops and sweaters), driving 65.1\\% post-cutoff catalog churn. To eliminate target leakage, each garment's launch-day text combines intrinsic catalog category and size range strictly with fit notes from held-out non-benchmark users recorded at or before the garment's first appearance.

For \\texttt{{media}} (IMDb releases~\\cite{{wan2019spoiler,misra2022imdb}}, \\texttt{{CC BY 4.0}}) and \\texttt{{knowledge}} (OpenAlex AI works~\\cite{{priem2022openalex}}, \\texttt{{CC0-1.0}}), distribution shift stems from multi-decade release waves and research topic evolution. Across \\texttt{{media}}, two decades of cinema shift toward franchise action and science-fiction releases while generating 67,426 Day-0 opening-window interactions. Across \\texttt{{knowledge}}, citation sequences enforce strict publication causality ($t_{{\\text{{cited}}}} < t_{{\\text{{citing}}}}$) as focus moves from Graph Neural Networks (GNNs) and domain adaptation in 2019-2021 ($T_1$ to $T_4$) to Large Language Model (LLM) reasoning, robotics reinforcement learning, and AI safety in 2024-2026 ($T_9$ to $T_{{12}}$).

\\section{{Codebook Geometry and Collision Drift}}
Dense sentence encoders such as the 384-dimensional \\texttt{{BAAI/\\allowbreak bge-small-en-v1.5}} model~\\cite{{xiao2024bge}} concentrate item vectors inside a narrow positive cone. Fitting Euclidean residual quantizers directly on uncentered embeddings causes severe Level-1 codebook collapse (1 of 24 active centroids in preliminary ablations). To isolate quantization geometry from centering artifacts, we apply causal pre-cutoff standardization $\\tilde{{x}}_i = (x_i - \\mu_{{\\le 4}}) / \\sigma_{{\\le 4}}$ using only $T_1$ to $T_4$ catalog statistics across every tokenizer.

We evaluate four $L=3$ tokenizers matched at $K=24$ for \\texttt{{fashion}} and \\texttt{{knowledge}} and $K=16$ for \\texttt{{media}}: (1) non-parametric \\texttt{{RQ-KMeans}}; (2) Euclidean \\texttt{{RQ-VAE}} ($\\lambda=1$, residual $v_{{l+1}} = v_l - e^{{(l)}}_{{c_l}}$)~\\cite{{rajput2023tiger}}; (3) Scale-Aware Residual Quantized Variational Autoencoder (\\texttt{{SRQ-VAE}}, from SIGER~\\cite{{xiao2027siger}}), which projects along unit codewords via $v_{{l+1}} = v_l - \\hat{{\\lambda}}_l \\hat{{e}}^{{(l)}}_{{c_l}}$ with $\\lambda_l^* = \\max(0, \\langle v_l, \\hat{{e}}^{{(l)}}_{{c_l}} \\rangle)$ quantized into $B=16$ causal quantile bins under quantization-aware fine-tuning; and (4) \\texttt{{Hybrid-CollabSID}}, which pairs two \\texttt{{SRQ-VAE}} semantic prefix levels with a Level-3 cluster fit on $T_1$ to $T_4$ truncated-SVD interaction factors and imputed via Ridge regression ($\\tilde{{x}} \\mapsto u_{{\\text{{collab}}}}$) for unseen arrivals.

Figure~\\ref{{fig:drift}}, Table~\\ref{{tab:tokenizers}}, and Figure~\\ref{{fig:diag}}(a) reveal two structural drift patterns. First, \\texttt{{SRQ-VAE}} cuts inter-level residual coupling $|\\cos(e_l, r_{{l+1}})|$ by $1.9\\times$ on \\texttt{{fashion}} ($0.1809 \\to 0.0940$) and $6.7\\times$ on \\texttt{{media}} and \\texttt{{knowledge}} ($0.0834 \\to 0.0125$ and $0.0847 \\to 0.0127$), yielding the lowest frozen $T_{{12}}$ collision rate in every domain (66.02\\%, 22.10\\%, and 38.64\\%) and staying within $0.4$ to $2.5$ percentage points of a $T_8$ refit. Second, although \\texttt{{Hybrid-\\allowbreak CollabSID}} achieves the lowest in-distribution $T_4$ collision rate on \\texttt{{fashion}} (30.90\\%) by separating visually similar garments through rental co-occurrence, its frozen collision rate surges by $+36.74$ percentage points by $T_{{12}}$ because Ridge-imputed collaborative vectors for out-of-distribution (OOD) categories shrink toward the pre-cutoff SVD origin.

\\begin{{figure*}}[!t]
  \\centering
  \\includegraphics[width=0.98\\textwidth]{{fig2_head_vs_cold_pareto.pdf}}
  \\caption{{Three-seed head-repeat memorization (Normalized Discounted Cumulative Gain, NDCG@10 $\\times 100$) versus Day-0 cold-start generalization (Recall@10 $\\times 100$) Pareto frontier across all six reference recommenders, annotated with warmed-up single-query P99 decode latency on Apple M2 Pro Metal Performance Shaders (\\texttt{{MPS}}). Error bars indicate $\\pm 1$ standard deviation across seeds.}}
  \\label{{fig:pareto}}
\\end{{figure*}}

\\begin{{table*}}[!b]
\\tablestyle{{5.4pt}}{{1.10}}
\\begin{{tabular}}{{llrrrrrrr}}
\\toprule
domain & model & params & all N@10 & head N@10 & warm N@10 & Day-0 R@10 & Day-0 leaf & P99 (ms) \\\\
\\midrule
{chr(10).join(tex_rec_rows)}
\\bottomrule
\\end{{tabular}}
\\caption{{Stratified sequential recommendation metrics ($\\times 100$, 3-seed mean $\\pm$ std across {tot_eval_queries:,} causal queries in $T_5$ to $T_{{12}}$) and warmed-up single-query P99 decode latency (ms) on Apple M2 Pro \\texttt{{MPS}}. N@10 denotes NDCG@10; R@10 denotes Recall@10; Day-0 leaf denotes prefix-trie leaf hit rate at 10. Best value per domain in each metric column is bolded.}}
\\label{{tab:recommenders}}
\\end{{table*}}

\\section{{Head Memorization, Cold Start, and Decode Latency}}
To evaluate retrieval quality and serving cost without confounding backbone capacity, we train six matched 2-layer causal Transformers ($d_{{\\text{{model}}}}=128$, 4 attention heads, sequence history 16, 3 seeds $\\{{42, 43, 44\\}}$) strictly on $T_1$ to $T_4$ prefixes ($\\tau < t$) and evaluate across {tot_eval_queries:,} causal test queries in $T_5$ to $T_{{12}}$ (24,000 stratified queries on \\texttt{{media}} and full test splits on \\texttt{{fashion}} and \\texttt{{knowledge}}). We compare: (1) atomic-ID \\texttt{{SASRec}}~\\cite{{kang2018sasrec}}; (2) continuous semantic two-tower \\texttt{{Dense-\\allowbreak SASRec}}, scoring unit-normalized active catalog vectors $x_i$ via scaled cosine similarity; (3) \\texttt{{TIGER-RQ}}, executing on-device GPU prefix-trie beam search ($B=16$) over \\texttt{{RQ-VAE}} tuples; (4) parameter-matched \\texttt{{SIGER-SRQ}} over \\texttt{{SRQ-VAE}} tuples; (5) single-pass 3-head parallel Multi-Token Prediction (MTP; \\texttt{{MTP-Rank}}) over \\texttt{{SRQ-VAE}} tuples, combining marginal token cross-entropy with the joint listwise sampled-softmax ranking objective of Oh et al.~\\cite{{oh2026netflix}}; and (6) \\texttt{{Hybrid-\\allowbreak CollabSID}}. Whenever multiple active items share a decoded leaf, items rank deterministically by strictly causal prior popularity ($\\text{{window}} < w$).

Figure~\\ref{{fig:pareto}} and Table~\\ref{{tab:recommenders}} expose a sharp head-versus-cold crossover across architectures. Atomic-ID \\texttt{{SASRec}} excels at memorizing pre-cutoff \\texttt{{head\\_repeat}} items ($3.52$ on \\texttt{{media}} and $5.06$ on \\texttt{{knowledge}}) at $396\\text{{K}}$ to $564\\text{{K}}$ parameters, yet scores identically zero on every post-cutoff \\texttt{{recent\\_warm}} and \\texttt{{day0\\_cold}} item. Continuous \\texttt{{Dense-SASRec}} ($366\\text{{K}}$ parameters) achieves the highest overall Normalized Discounted Cumulative Gain (NDCG@10) across all three domains and exceeds the best discrete Semantic-ID model on Day-0 Recall@10 by $1.9\\times$ to $6.7\\times$ ($0.60$ vs.\\ $0.09$ on \\texttt{{fashion}}, $2.95$ vs.\\ $1.23$ on \\texttt{{media}}, and $1.74$ vs.\\ $0.92$ on \\texttt{{knowledge}}).

Comparing Day-0 item recall against Day-0 leaf hit rate in Table~\\ref{{tab:recommenders}} explains why discrete SIDs trail continuous dense retrieval on new arrivals. On \\texttt{{fashion}}, \\texttt{{TIGER-RQ}} and \\texttt{{SIGER-SRQ}} route $23.06\\%$ and $22.47\\%$ of zero-shot Day-0 queries to the exact ground-truth leaf within the top-10 beams, yet achieve only $0.02\\%$ and $0.01\\%$ item-level Day-0 Recall@10 because colliding leaves contain popular pre-cutoff garments that dominate causal tie-breaking. Conversely, discrete prefix-conditioned decoding compresses head-item structure efficiently: at $280\\text{{K}}$ to $287\\text{{K}}$ parameters (22\\% to 49\\% smaller than dense and atomic-ID baselines), \\texttt{{TIGER-RQ}} and \\texttt{{SIGER-SRQ}} lift \\texttt{{head\\_repeat}} NDCG@10 on \\texttt{{fashion}} to $3.06$ and $2.75$ ($2.1\\times$ and $1.9\\times$ over \\texttt{{Dense-SASRec}} at $1.44$), and \\texttt{{SIGER-SRQ}} reaches $4.31$ versus $3.86$ on \\texttt{{knowledge}}.

On serving physics (Figure~\\ref{{fig:diag}}(c) and Table~\\ref{{tab:recommenders}}), replacing 3-step sequential GPU prefix-trie beam search with single-pass parallel \\texttt{{MTP-Rank}} reduces warmed-up single-query P99 latency on Apple M2 Pro Metal Performance Shaders (\\texttt{{MPS}}) from $7.00$ to $7.09$~ms down to $3.12$~ms on \\texttt{{fashion}} ($2.24\\times$ to $2.27\\times$ speedup), from $4.73$ to $7.00$~ms down to $2.98$~ms on \\texttt{{media}} ($1.59\\times$ to $2.35\\times$), and from $4.74$ to $5.21$~ms down to $3.98$~ms on \\texttt{{knowledge}} ($1.19\\times$ to $1.31\\times$). Listwise ranking calibration also makes \\texttt{{MTP-Rank}} the strongest pure-content discrete SID architecture on Day-0 cold recall across all three domains (and overall discrete leader on \\texttt{{media}} at $1.23$ and \\texttt{{knowledge}} at $0.92$), trading off joint prefix-conditioned head memorization when backbone capacity is small ($d_{{\\text{{model}}}}=128$).

\\begin{{figure*}}[!t]
  \\centering
  \\includegraphics[width=0.98\\textwidth]{{fig3_orthogonality_and_latency.pdf}}
  \\caption{{(a) Mean inter-level residual coupling $|\\cos(e_l, r_{{l+1}})|$ across frozen $T_4$ tokenizers; (b) downstream $T_9$ to $T_{{12}}$ accuracy collapse when refitting a codebook at $T_8$ without retraining the sequential ranker versus weight-only and joint refresh on \\texttt{{SIGER-SRQ}}; (c) warmed-up single-query P99 decode latency (ms) on Apple M2 Pro \\texttt{{MPS}}.}}
  \\label{{fig:diag}}
\\end{{figure*}}

\\section{{Codebook Refits and Vocabulary Mutation}}
A natural operational response to codebook collision drift is to refit the tokenizer periodically on accumulated catalog items. To test how mid-stream re-tokenization interacts with a deployed sequential model, we evaluate four lifecycle regimes at the midpoint $T_8$ across windows $T_9$ to $T_{{12}}$: keeping both $T_4$ codes and $T_4$ ranker frozen; feeding refit $T_8$ codes into the frozen $T_4$ ranker; retraining the ranker on $T_1$ to $T_8$ interactions while keeping the $T_4$ codebook frozen; and jointly refitting the $T_8$ codebook and retraining the $T_8$ ranker.

\\begin{{table*}}[!t]
\\tablestyle{{4.9pt}}{{1.12}}
\\begin{{tabular}}{{llrrrrrrrr}}
\\toprule
 & & \\multicolumn{{4}}{{c}}{{overall NDCG@10 ($T_9$ to $T_{{12}}$, $\\times 100$)}} & \\multicolumn{{4}}{{c}}{{overall Recall@10 ($T_9$ to $T_{{12}}$, $\\times 100$)}} \\\\
\\cmidrule(lr){{3-6}} \\cmidrule(lr){{7-10}}
domain & model & \\shortstack{{frozen $T_4$\\\\frozen $T_4$}} & \\shortstack{{refit $T_8$\\\\frozen $T_4$}} & \\shortstack{{frozen $T_4$\\\\retrain $T_8$}} & \\shortstack{{refit $T_8$\\\\retrain $T_8$}} & \\shortstack{{frozen $T_4$\\\\frozen $T_4$}} & \\shortstack{{refit $T_8$\\\\frozen $T_4$}} & \\shortstack{{frozen $T_4$\\\\retrain $T_8$}} & \\shortstack{{refit $T_8$\\\\retrain $T_8$}} \\\\
\\midrule
{chr(10).join(tex_t8_rows)}
\\bottomrule
\\end{{tabular}}
\\caption{{Downstream $T_9$ to $T_{{12}}$ overall NDCG@10 and Recall@10 ($\\times 100$) across four codebook / ranker lifecycle regimes (top line: codebook state; bottom line: ranker state). Refitting the codebook at $T_8$ without retraining the $T_4$ ranker triggers severe vocabulary-mutation loss, whereas retraining ranker weights over frozen $T_4$ \\texttt{{SRQ-VAE}} codes recovers nearly all of a full joint re-index. Best result per row within each metric block is bolded.}}
\\label{{tab:t8}}
\\end{{table*}}

Table~\\ref{{tab:t8}} and Figure~\\ref{{fig:diag}}(b) quantify the vocabulary-mutation trap. Unsupervised residual-quantization refits at $T_8$ rotate and permute cluster centroids, mutating over 99\\% of historical 3-level item tuples and degrading a frozen $T_4$ ranker's NDCG@10 by 34\\% to 68\\% on \\texttt{{SIGER-SRQ}} and 12\\% to 92\\% on \\texttt{{Hybrid-CollabSID}} ($0.70 \\to 0.22$ and $0.77 \\to 0.06$ on \\texttt{{knowledge}}). Retraining ranker weights at $T_8$ over a frozen \\texttt{{SRQ-VAE}} codebook captures 96\\% to 97\\% of the accuracy of a full joint re-index on \\texttt{{media}} ($0.78$ versus $0.81$) and \\texttt{{knowledge}} ($1.01$ versus $1.04$) with zero catalog re-indexing. By contrast, \\texttt{{Hybrid-CollabSID}} gains an additional 13\\% to 28\\% from a full joint $T_8$ codebook and ranker refresh ($0.75 \\to 0.96$ on \\texttt{{media}} and $0.78 \\to 0.88$ on \\texttt{{knowledge}}), where fresh interaction data replaces noisy linear collaborative imputations.

\\section{{Related Work}}
\\paragraph{{Discrete semantic indexing and generative recommendation.}} Differentiable Search Index (DSI)~\\cite{{tay2022dsi}} and TIGER~\\cite{{rajput2023tiger}} formulated retrieval as autoregressive decoding over hierarchical discrete identifiers derived from VQ-VAE~\\cite{{oord2017vqvae}} and RQ-VAE~\\cite{{lee2022rqvae}}. Subsequent industrial studies showed that Semantic IDs improve ranking generalization over random hashing at YouTube scale~\\cite{{singh2024better}}, compared prefix beam search against listwise-calibrated parallel MTP on billion-parameter backbones at Netflix~\\cite{{oh2026netflix}}, accelerated wide-beam trie decoding via row-tiled GPU kernels~\\cite{{yang2026recogem}}, and reduced inter-level residual correlation via scale-aware projection~\\cite{{xiao2027siger}}. \\bench unifies these tokenization, decoding, and serving axes under longitudinal catalog churn.

\\paragraph{{Temporal data leakage in recommender evaluation.}} Ji et al.~\\cite{{ji2023leakage}} demonstrated that random and leave-last-one-out splits without global timestamp cutoffs leak future item popularity into offline training. \\bench extends strict point-in-time causality from interaction splitting to feature curation, embedding standardization, and Semantic-ID codebook fitting~\\cite{{misra2021sculpting}}.

\\section{{Limitations and Ethical Scope}}
\\bench pairs moderate catalog sizes ($1.6\\text{{K}}$ to $5.5\\text{{K}}$ items per domain) with proportional codebooks $K \\in \\{{16, 24\\}}$ ($N / K^3 \\approx 0.39$) so researchers can run multi-seed lifecycle sweeps on a single workstation GPU. At billion-parameter LLM scale with deeper codebooks ($K \\ge 256$), prefix-conditioned beam search narrows or reverses the overall quality gap relative to factorized MTP~\\cite{{oh2026netflix}}. Quarterly OpenAlex sampling ranks works by cumulative citations, introducing citation survivorship bias in early windows, and upstream IMDb metadata carries academic non-commercial research terms. All user identifiers are pseudonymized keys with zero personally identifiable data.

\\section{{Conclusion and Discussion}}
\\bench establishes a zero-leakage longitudinal testbed for generative recommendation under realistic catalog turnover. For practitioners designing production stacks, our experiments suggest three concrete guidelines: (1) use scale-aware orthogonal quantization (\\texttt{{SRQ-VAE}}) when freezing pure-content codebooks across quarters so frequent ranker weight refreshes can avoid costly catalog re-indexing; (2) pair discrete Semantic-ID generators with a continuous dense retrieval path or hybrid intra-leaf ranker whenever Day-0 cold-start inventory is business-important, rather than relying on popularity tie-breaking inside colliding leaves; and (3) reserve collaborative Semantic-ID levels for pipelines equipped to run synchronized codebook and ranker re-indexes or Procrustes-aligned centroid continuation. Code, Parquet splits, precomputed \\texttt{{FP16}} embeddings, and Croissant 1.0 metadata are released at \\href{{https://github.com/rishabhmisra/DriftSID-Bench}}{{\\texttt{{github.com/\\allowbreak rishabhmisra/\\allowbreak DriftSID-Bench}}}}.

\\paragraph{{Acknowledgments.}} We thank arXiv for access to its open-access interoperability infrastructure and OpenAlex for maintaining an open CC0 scholarly graph.

\\FloatBarrier
\\begin{{thebibliography}}{{17}}
\\bibitem{{oord2017vqvae}} A. van den Oord, O. Vinyals, and K. Kavukcuoglu. Neural discrete representation learning. In \\emph{{NeurIPS}}, 2017.
\\bibitem{{kang2018sasrec}} W.-C. Kang and J. McAuley. Self-attentive sequential recommendation. In \\emph{{ICDM}}, 2018.
\\bibitem{{misra2018recsys}} R. Misra, M. Wan, and J. McAuley. Decomposing fit semantics for product size recommendation in metric spaces. In \\emph{{ACM RecSys}}, 2018.
\\bibitem{{wan2019spoiler}} M. Wan, R. Misra, N. Nakashole, and J. McAuley. Fine-grained spoiler detection from large-scale review corpora. In \\emph{{ACL}}, 2019.
\\bibitem{{misra2021sculpting}} R. Misra and J. Grover. \\emph{{Sculpting Data for ML: The First Act of Machine Learning}}. 2021.
\\bibitem{{lee2022rqvae}} D. Lee, C. Kim, S. Kim, M. Cho, and W.-S. Han. Autoregressive image generation using residual quantization. In \\emph{{CVPR}}, 2022.
\\bibitem{{priem2022openalex}} J. Priem, H. Piwowar, and R. Orr. OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts. \\emph{{arXiv:2205.01833}}, 2022.
\\bibitem{{tay2022dsi}} Y. Tay, V. Q. Tran, M. Dehghani, J. Ni, D. Bahri, H. Mehta, Z. Qin, K. Hui, Z. Zhao, J. Gupta, T. Schuster, W. W. Cohen, and D. Metzler. Transformer memory as a differentiable search index. In \\emph{{NeurIPS}}, 2022.
\\bibitem{{misra2022imdb}} R. Misra. IMDB spoiler dataset. \\emph{{arXiv:2212.06034}}, 2022.
\\bibitem{{ji2023leakage}} Y. Ji, A. Sun, J. Zhang, and C. Li. A critical study on data leakage in recommender system offline evaluation. \\emph{{ACM TOIS}}, 2023.
\\bibitem{{rajput2023tiger}} S. Rajput, N. Mehta, A. Singh, R. H. Keshavan, T. Vu, L. Heldt, L. Hong, Y. Tay, V. Q. Tran, J. Samost, M. Kula, E. H. Chi, and M. Sathiamoorthy. Recommender systems with generative retrieval. In \\emph{{NeurIPS}}, 2023.
\\bibitem{{singh2024better}} A. Singh, T. Vu, N. Mehta, R. Keshavan, M. Sathiamoorthy, Y. Zheng, L. Hong, L. Heldt, L. Wei, D. Tandon, E. Chi, and X. Yi. Better generalization with semantic IDs: A case study in ranking for recommendations. In \\emph{{ACM RecSys}}, 2024.
\\bibitem{{xiao2024bge}} S. Xiao, Z. Liu, P. Zhang, N. Muennighoff, D. Lian, and J.-Y. Nie. C-Pack: Packaged resources to advance general Chinese embedding. In \\emph{{SIGIR}}, 2024.
\\balance
\\bibitem{{akhtar2024croissant}} M. Akhtar, O. Benjelloun, C. Conforti, L. Foschini, J. Giner-Miguelez, P. Gijsbers, S. Goswami, N. Jain, M. Karamousadakis, M. Kuchnik, et al. Croissant: A metadata format for ML-ready datasets. In \\emph{{NeurIPS Datasets and Benchmarks}}, 2024.
\\bibitem{{oh2026netflix}} S. Oh, F. Amat Gil, E. Smothers, D. Iter, M. Thornburg, D. M. Argaw, S. Medapati, T. Wang, R. Verma, Q. Xu, H. Syal, E. Gholami, M. Bhattacharya, and A. Rastogi. Personalized LLM recommendation with semantic IDs: Autoregressive beam search vs. multi-token prediction at industry scale. \\emph{{arXiv:2610.15864}}, 2026.
\\bibitem{{yang2026recogem}} X. Yang, Y. Zhao, J. Yang, F. Zhang, E. Zhao, L. Zeng, C. Peng, M. Xie, J. Liu, X. Liang, and Y. Qiu. RecoGEM: A serving system for production-scale generative recommendation. \\emph{{arXiv:2611.12296}}, 2026.
\\bibitem{{xiao2027siger}} P. Xiao, J. Zha, Z. Li, H. Chen, C. Dong, X. Lu, K. Ji, and H. Zhang. Scale-aware identifiers for generative recommendation. In \\emph{{ICLR}}, 2027.
\\end{{thebibliography}}

\\end{{document}}
"""
    audit_text_hygiene(tex, "driftsid_bench.tex")
    return tex


def compile_latex_pdf(tex_path: str) -> str:
    tectonic_bin = shutil.which("tectonic") or "/opt/homebrew/bin/tectonic"
    if not os.path.exists(tectonic_bin):
        raise RuntimeError("tectonic compiler not found; install tectonic to compile driftsid_bench.tex")
    proc = subprocess.run(
        [tectonic_bin, "-o", PAPER_ROOT, tex_path],
        cwd=PAPER_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Tectonic compilation failed:\\n{proc.stdout}\\n{proc.stderr}")
    for line in (proc.stdout + "\\n" + proc.stderr).splitlines():
        if "warning:" in line.lower() or "overfull" in line.lower() or "underfull" in line.lower():
            print("[tectonic]", line)
    return os.path.join(PAPER_ROOT, "driftsid_bench.pdf")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--website-dir",
        default=os.path.join(Path(REPO_ROOT).parent, "rishabhmisra.github.io"),
        help="Optional local rishabhmisra.github.io path to sync datasets/driftsid-bench.md.",
    )
    args = parser.parse_args()

    with open(os.path.join(DATA_ROOT, "benchmark_summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(os.path.join(RESULTS_ROOT, "phase2_tokenizer_drift_all.json"), "r", encoding="utf-8") as f:
        p2 = json.load(f)
    with open(os.path.join(RESULTS_ROOT, "phase3_recommender_eval_all.json"), "r", encoding="utf-8") as f:
        p3 = json.load(f)
    with open(os.path.join(RESULTS_ROOT, "phase3_t8_lifecycle_all.json"), "r", encoding="utf-8") as f:
        t8 = json.load(f)

    gh_md = build_markdown_readme(summary, p2, p3, t8, for_hf=False)
    with open(os.path.join(REPO_ROOT, "README.md"), "w", encoding="utf-8") as f:
        f.write(gh_md)
    print("Saved zero-defect GitHub README.md")

    hf_md = build_hf_frontmatter() + build_markdown_readme(summary, p2, p3, t8, for_hf=True)
    with open(os.path.join(PAPER_ROOT, "hf_README.md"), "w", encoding="utf-8") as f:
        f.write(hf_md)
    print("Saved zero-defect Hugging Face paper/hf_README.md")

    tex = build_latex_manuscript(summary, p2, p3, t8)
    tex_path = os.path.join(PAPER_ROOT, "driftsid_bench.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex)

    stale_typ = os.path.join(PAPER_ROOT, "driftsid_bench.typ")
    if os.path.exists(stale_typ):
        os.remove(stale_typ)

    out_pdf = compile_latex_pdf(tex_path)
    print(f"Compiled authoritative LaTeX vector PDF: {out_pdf} ({os.path.getsize(out_pdf):,} bytes)")

    if args.website_dir and os.path.isdir(os.path.join(args.website_dir, "datasets")):
        web_md = build_website_markdown(p2, p3, t8)
        web_out = os.path.join(args.website_dir, "datasets", "driftsid-bench.md")
        with open(web_out, "w", encoding="utf-8") as f:
            f.write(web_md)
        print("Synced website hub:", web_out)

    print("=== PHASE 5 (v3) COMPLETE ===")


if __name__ == "__main__":
    main()
