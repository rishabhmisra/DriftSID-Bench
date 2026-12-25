"""
Phase 4: Generate Publication Figures (Pure #FFFFFF Canvas) + NeurIPS 2027 Croissant 1.0 JSON-LD
Reads 100% real metrics from results/phase2_tokenizer_drift_all.json and results/phase3_recommender_eval_all.json.
"""
import hashlib
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/Users/rishabhmisra/Documents/website/DriftSID-Bench"
DATA_ROOT = os.path.join(REPO_ROOT, "data")
RESULTS_ROOT = os.path.join(REPO_ROOT, "results")
FIG_ROOT = os.path.join(REPO_ROOT, "figures")
os.makedirs(FIG_ROOT, exist_ok=True)

DOMAINS = ["fashion", "media", "knowledge"]
DOMAIN_TITLES = {
    "fashion": "Fashion (RentTheRunway, 65% Churn)",
    "media": "Media (IMDb Releases, 36% Churn)",
    "knowledge": "Knowledge (OpenAlex AI 2019-2026, 55% Churn)",
}

PALETTE = {
    "rq_kmeans": "#64748B",
    "rq_vae": "#D97706",
    "srq_vae": "#0F766E",
    "hybrid_sid": "#7C3AED",
    "SASRec": "#DC2626",
    "TIGER-RQ": "#D97706",
    "SIGER-SRQ": "#0F766E",
    "MTP-Rank": "#2563EB",
    "Hybrid-CollabSID": "#7C3AED",
}

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#E2E8F0",
    "legend.fontsize": 9.2,
})


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def plot_fig1_codebook_drift(p2: dict):
    """3-panel collision drift trajectory T_4..T_12 comparing Frozen-T4 vs Periodic Refit-T8."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), sharey=False)
    windows = list(range(4, 13))

    method_specs = [
        ("rq_kmeans", "RQ-KMeans (Frozen T4)", "-", "o", 2.0),
        ("rq_vae", "RQ-VAE (Frozen T4)", "-", "s", 2.3),
        ("srq_vae", "SRQ-VAE / SIGER (Frozen T4)", "-", "^", 2.5),
        ("hybrid_sid", "Hybrid Collab-SID (Frozen T4)", "-", "D", 2.2),
    ]

    for ax, dom in zip(axes, DOMAINS):
        methods = p2[dom]["methods"]
        for key, label, ls, mk, lw in method_specs:
            traj = methods[f"{key}_frozenT4"]["trajectory"]
            ys = [r["cum_collision_pct"] for r in traj]
            ax.plot(windows, ys, linestyle=ls, marker=mk, markersize=5.2, linewidth=lw,
                    color=PALETTE[key], label=label)

        # Also plot Periodic Refit T8 for SRQ-VAE & RQ-VAE from T_8..T_12 (dashed)
        for key, short_lbl in [("rq_vae", "RQ-VAE (Refit T8)"), ("srq_vae", "SRQ-VAE (Refit T8)")]:
            traj_r = methods[f"{key}_refitT8"]["trajectory"]
            xs_r = [r["window"] for r in traj_r if r["window"] >= 8]
            ys_r = [r["cum_collision_pct"] for r in traj_r if r["window"] >= 8]
            ax.plot(xs_r, ys_r, linestyle=":", marker="x", markersize=5.5, linewidth=1.8,
                    color=PALETTE[key], alpha=0.85, label=short_lbl)

        ax.axvline(8, color="#94A3B8", linestyle="--", linewidth=1.0)
        ax.text(8.12, ax.get_ylim()[0] + 0.04 * (ax.get_ylim()[1] - ax.get_ylim()[0] + 1),
                "T8 Refit", fontsize=8.5, color="#475569")
        ax.set_title(DOMAIN_TITLES[dom], pad=10, color="#0F172A")
        ax.set_xlabel("Chronological Window (T4 Freeze -> T12)", color="#334155")
        ax.set_xticks(windows)
        ax.set_xticklabels([f"T{w}" for w in windows])
        ax.grid(True, alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Cumulative SID Collision Rate (%)", color="#334155")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02),
               framealpha=0.98, columnspacing=1.5)
    fig.suptitle("DriftSID-Bench: Semantic-ID Codebook Collision Drift Across 12 Chronological Windows",
                 fontsize=13.2, fontweight="bold", color="#0F172A", y=0.98)
    plt.tight_layout(rect=[0.0, 0.12, 1.0, 0.93])
    out = os.path.join(FIG_ROOT, "fig1_codebook_drift.png")
    plt.savefig(out, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def plot_fig2_head_vs_cold_pareto(p3: dict):
    """3-panel Head-Repeat NDCG@10 vs Day-0 Cold Recall@10 Pareto frontier across all 5 recommenders."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    model_order = ["SASRec", "TIGER-RQ", "SIGER-SRQ", "MTP-Rank", "Hybrid-CollabSID"]
    markers = {
        "SASRec": "X",
        "TIGER-RQ": "s",
        "SIGER-SRQ": "^",
        "MTP-Rank": "o",
        "Hybrid-CollabSID": "D",
    }

    for ax, dom in zip(axes, DOMAINS):
        dm = p3[dom]
        xs_all, ys_all = [], []
        for mn in model_order:
            r = dm[mn]
            x = r["cohorts"]["head_repeat"]["ndcg10"]
            y = r["cohorts"]["day0_cold"]["recall10"]
            lat = r["latency_p99_ms"]
            xs_all.append(x)
            ys_all.append(y)
            ax.scatter(x, y, s=140, color=PALETTE[mn], marker=markers[mn],
                       edgecolors="#0F172A", linewidths=0.8, zorder=4, label=mn)

        # Exact clean per-domain label placement so zero boxes touch markers or axes
        manual_offsets = {
            "fashion": {
                "MTP-Rank": (10, -4, "left"),
                "Hybrid-CollabSID": (-10, 10, "right"),
                "SIGER-SRQ": (-10, 12, "right"),
                "TIGER-RQ": (10, 8, "left"),
                "SASRec": (0, 11, "center"),
            },
            "media": {
                "MTP-Rank": (10, -6, "left"),
                "Hybrid-CollabSID": (10, -4, "left"),
                "TIGER-RQ": (-12, -16, "right"),
                "SIGER-SRQ": (-4, 13, "center"),
                "SASRec": (-10, 8, "right"),
            },
            "knowledge": {
                "MTP-Rank": (10, 2, "left"),
                "Hybrid-CollabSID": (-10, -22, "right"),
                "TIGER-RQ": (10, -6, "left"),
                "SIGER-SRQ": (-10, 4, "right"),
                "SASRec": (10, 6, "left"),
            },
        }
        x_span = max(xs_all) - min(xs_all) + 1e-4
        y_span = max(ys_all) - min(ys_all) + 1e-4
        for mn in model_order:
            x = dm[mn]["cohorts"]["head_repeat"]["ndcg10"]
            y = dm[mn]["cohorts"]["day0_cold"]["recall10"]
            lat = dm[mn]["latency_p99_ms"]
            dx, dy, ha = manual_offsets[dom][mn]
            ax.annotate(
                f"{mn}\n({lat:.1f}ms)",
                xy=(x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                fontsize=8.2,
                fontweight="bold",
                color=PALETTE[mn],
                arrowprops=dict(arrowstyle="-", color="#CBD5E1", lw=0.8),
                bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#CBD5E1", alpha=0.96),
            )

        ax.set_xlim(max(-0.01, min(xs_all) - 0.18 * x_span), max(xs_all) + 0.28 * x_span)
        ax.set_ylim(max(-0.005, min(ys_all) - 0.16 * y_span), max(ys_all) + 0.25 * y_span)
        ax.set_title(DOMAIN_TITLES[dom], pad=10, color="#0F172A")
        ax.set_xlabel("Head-Repeat NDCG@10 (Memorization)", color="#334155")
        ax.grid(True, alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Day-0 Cold Recall@10 (Zero-Shot Generalization)", color="#334155")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02),
               framealpha=0.98)
    fig.suptitle("Head-Memorization vs. Day-0 Cold-Start Pareto Frontier (Annotated With P99 Decode Latency)",
                 fontsize=13.0, fontweight="bold", color="#0F172A", y=0.98)
    plt.tight_layout(rect=[0.0, 0.08, 1.0, 0.93])
    out = os.path.join(FIG_ROOT, "fig2_head_vs_cold_pareto.png")
    plt.savefig(out, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def plot_fig3_orthogonality_and_latency(p2: dict, p3: dict):
    """2-panel figure: (Left) Residual Orthogonality Coupling |cos(e_l, r_{l+1})|; (Right) Real P99 Decode Latency (ms)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.8))
    x = np.arange(len(DOMAINS))
    dom_short = ["Fashion", "Media", "Knowledge"]

    # Panel 1: Mean |cos(e_l, r_{l+1})| (Lower is more orthogonal -> less residual drift!)
    tok_keys = [("rq_kmeans", "RQ-KMeans"), ("rq_vae", "RQ-VAE (lambda=1)"), ("srq_vae", "SRQ-VAE / SIGER")]
    w = 0.25
    for idx, (tk, lbl) in enumerate(tok_keys):
        vals = [p2[d]["methods"][f"{tk}_frozenT4"]["mean_abs_cos_orth_all"] for d in DOMAINS]
        bars = ax1.bar(x + (idx - 1) * w, vals, width=w, color=PALETTE[tk], label=lbl, edgecolor="#0F172A", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.0022, f"{v:.3f}", ha="center", va="bottom", fontsize=8.4, color="#1E293B")

    ax1.set_xticks(x)
    ax1.set_xticklabels(dom_short)
    ax1.set_ylabel(r"Mean Residual Coupling $|\cos(e_l, r_{l+1})|$ (Lower = Orthogonal)", color="#334155")
    ax1.set_title("A. Scale-Aware Projection Eliminates Residual Coupling", pad=10, color="#0F172A")
    ax1.set_ylim(0, max(p2[d]["methods"]["rq_vae_frozenT4"]["mean_abs_cos_orth_all"] for d in DOMAINS) * 1.28)
    ax1.grid(True, axis="y", alpha=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right")

    # Panel 2: Single-Query P99 Decode Latency (ms) on Apple M2 Pro MPS
    lat_models = ["SASRec", "MTP-Rank", "TIGER-RQ", "SIGER-SRQ", "Hybrid-CollabSID"]
    w2 = 0.16
    max_lat = 0.0
    for idx, mn in enumerate(lat_models):
        vals = [p3[d][mn]["latency_p99_ms"] for d in DOMAINS]
        max_lat = max(max_lat, max(vals))
        bars = ax2.bar(x + (idx - 2) * w2, vals, width=w2, color=PALETTE[mn], label=mn, edgecolor="#0F172A", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, color="#1E293B")

    ax2.set_xticks(x)
    ax2.set_xticklabels(dom_short)
    ax2.set_ylabel("Single-Query P99 Decode Latency (ms, Apple M2 Pro MPS)", color="#334155")
    ax2.set_title("B. Parallel MTP-Rank vs. 3-Step Autoregressive Trie Beam Search", pad=10, color="#0F172A")
    ax2.set_ylim(0, max_lat * 1.24)
    ax2.grid(True, axis="y", alpha=0.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", ncol=2, fontsize=8.4)

    plt.tight_layout()
    out = os.path.join(FIG_ROOT, "fig3_orthogonality_and_latency.png")
    plt.savefig(out, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def generate_croissant(summary: dict):
    """Build NeurIPS 2027 Evaluation & Datasets Track Croissant 1.0 + RAI JSON-LD manifest."""
    distributions = []
    record_sets = []

    for dom in DOMAINS:
        d_dir = os.path.join(DATA_ROOT, dom)
        for fname, desc in [
            ("items.parquet", f"Launch-day catalog metadata and causal first_seen_window for {dom} domain."),
            ("interactions.parquet", f"Chronological 12-window user-item interactions with causal lifecycle cohort labels for {dom} domain."),
            ("sids_srq_vae_frozenT4.parquet", f"Reference SRQ-VAE (SIGER) Semantic IDs frozen at T4 for {dom} domain."),
        ]:
            fpath = os.path.join(d_dir, fname)
            rel_path = f"data/{dom}/{fname}"
            fid = f"{dom}_{fname.replace('.parquet', '')}"
            distributions.append({
                "@type": "cr:FileObject",
                "@id": fid,
                "name": rel_path,
                "description": desc,
                "contentUrl": f"https://huggingface.co/datasets/rishabhmisra/driftsid-bench/resolve/main/{rel_path}",
                "encodingFormat": "application/vnd.apache.parquet",
                "sha256": sha256_file(fpath),
                "contentSize": f"{os.path.getsize(fpath)} B",
            })

        record_sets.append({
            "@type": "cr:RecordSet",
            "@id": f"{dom}_interactions_records",
            "name": f"{dom}_interactions",
            "description": (
                f"{summary[dom]['interactions_total']:,} chronological interactions across "
                f"{summary[dom]['users']:,} users and {summary[dom]['items_total']:,} items "
                f"({summary[dom]['time_min'][:10]} to {summary[dom]['time_max'][:10]})."
            ),
            "field": [
                {"@type": "cr:Field", "@id": f"{dom}_inter/user_idx", "name": "user_idx", "dataType": "sc:Integer",
                 "source": {"fileObject": {"@id": f"{dom}_interactions"}, "extract": {"column": "user_idx"}}},
                {"@type": "cr:Field", "@id": f"{dom}_inter/item_idx", "name": "item_idx", "dataType": "sc:Integer",
                 "source": {"fileObject": {"@id": f"{dom}_interactions"}, "extract": {"column": "item_idx"}}},
                {"@type": "cr:Field", "@id": f"{dom}_inter/timestamp", "name": "timestamp", "dataType": "sc:DateTime",
                 "source": {"fileObject": {"@id": f"{dom}_interactions"}, "extract": {"column": "timestamp"}}},
                {"@type": "cr:Field", "@id": f"{dom}_inter/window", "name": "window", "dataType": "sc:Integer",
                 "source": {"fileObject": {"@id": f"{dom}_interactions"}, "extract": {"column": "window"}}},
                {"@type": "cr:Field", "@id": f"{dom}_inter/cohort", "name": "cohort", "dataType": "sc:Text",
                 "source": {"fileObject": {"@id": f"{dom}_interactions"}, "extract": {"column": "cohort"}}},
            ],
        })

    croissant = {
        "@context": {
            "@language": "en",
            "@vocab": "https://schema.org/",
            "citeAs": "cr:citeAs",
            "column": "cr:column",
            "conformsTo": "dct:conformsTo",
            "cr": "http://mlcommons.org/croissant/",
            "rai": "http://mlcommons.org/croissant/RAI/",
            "data": {"@id": "cr:data", "@type": "@json"},
            "dataType": {"@id": "cr:dataType", "@type": "@vocab"},
            "dct": "http://purl.org/dc/terms/",
            "extract": "cr:extract",
            "field": "cr:field",
            "fileObject": "cr:fileObject",
            "fileProperty": "cr:fileProperty",
            "fileSet": "cr:fileSet",
            "recordSet": "cr:recordSet",
            "sc": "https://schema.org/",
            "source": "cr:source",
        },
        "@type": "sc:Dataset",
        "name": "DriftSID-Bench",
        "description": (
            "A 3-domain, 12-window chronological benchmark for measuring Semantic-ID codebook drift, "
            "residual orthogonality, head-item memorization vs. Day-0 cold-start retrieval, and "
            "decode latency in generative recommender systems. Strictly zero future-item leakage across "
            "400,168 interactions, 23,019 users, and 12,312 items (57.3% post-cutoff catalog arrival)."
        ),
        "conformsTo": "http://mlcommons.org/croissant/1.0",
        "version": "1.0.0",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "url": "https://rishabhmisra.github.io/datasets/driftsid-bench/",
        "sameAs": [
            "https://huggingface.co/datasets/rishabhmisra/driftsid-bench",
            "https://github.com/rishabhmisra/DriftSID-Bench",
            "https://www.kaggle.com/datasets/rmisra/driftsid-bench",
        ],
        "creator": {
            "@type": "sc:Person",
            "name": "Rishabh Misra",
            "url": "https://rishabhmisra.github.io/",
            "email": "rishabhmisra33@gmail.com",
        },
        "datePublished": "2026-12-25",
        "keywords": [
            "Generative Recommendation",
            "Semantic IDs",
            "RQ-VAE",
            "Scale-Aware Quantization",
            "Codebook Drift",
            "Cold-Start Recommendation",
            "Sequential Recommendation",
            "RecSys Benchmark",
        ],
        "citeAs": (
            "@article{misra2026driftsidbench,\n"
            "  title={DriftSID-Bench: Measuring Semantic-ID Codebook Drift, Head-vs-Cold Trade-Offs, "
            "and Serving Physics in Generative Recommendation},\n"
            "  author={Misra, Rishabh},\n"
            "  year={2026},\n"
            "  url={https://rishabhmisra.github.io/datasets/driftsid-bench/}\n"
            "}"
        ),
        "rai:dataCollection": (
            "Compiled exclusively from 100% permissively licensed public datasets: "
            "RentTheRunway (CC BY 4.0, Misra et al. RecSys 2018), IMDb Reviews & Movie Metadata "
            "(CC BY 4.0, Misra 2019), and OpenAlex Artificial Intelligence Works 2019-2026 (CC0-1.0). "
            "Zero proprietary employer data and zero unlicensed scraped catalogs."
        ),
        "rai:dataPreprocessingProtocol": (
            "Chronological 12-window quantile partitioning (T_1..T_12). All Semantic-ID tokenizers "
            "and recommenders fit strictly on T_1..T_4; launch-day item text excludes future reviews; "
            "evaluation enforces timestamp < target_timestamp and cumulative catalog masks (first_seen_window <= w)."
        ),
        "rai:dataUseCases": (
            "Benchmarking RQ-VAE, RQ-KMeans, SRQ-VAE/SIGER, Hybrid Collab-SID, and Multi-Token Prediction "
            "(MTP-Rank) under realistic multi-year catalog churn and topic drift."
        ),
        "rai:dataLimitations": (
            "Catalog scales (1.5K-5.5K items per domain) are scaled proportionally with codebook sizes K in {16, 24} "
            "(matching industrial N/K^3 load factors of ~0.38-0.40) to enable reproducible single-GPU / Apple Silicon benchmarking; "
            "no raw user PII is included (all user IDs are pseudonymized opaque keys)."
        ),
        "distribution": distributions,
        "recordSet": record_sets,
    }

    out = os.path.join(REPO_ROOT, "croissant.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(croissant, f, indent=2)
    print("Saved", out)


def main():
    with open(os.path.join(DATA_ROOT, "benchmark_summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(os.path.join(RESULTS_ROOT, "phase2_tokenizer_drift_all.json"), "r", encoding="utf-8") as f:
        p2 = json.load(f)
    with open(os.path.join(RESULTS_ROOT, "phase3_recommender_eval_all.json"), "r", encoding="utf-8") as f:
        p3 = json.load(f)

    plot_fig1_codebook_drift(p2)
    plot_fig2_head_vs_cold_pareto(p3)
    plot_fig3_orthogonality_and_latency(p2, p3)
    generate_croissant(summary)
    print("=== PHASE 4 PLOTS & CROISSANT 1.0 COMPLETE ===")


if __name__ == "__main__":
    main()
