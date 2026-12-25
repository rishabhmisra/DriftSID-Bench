"""
Phase 4 (v2 - Strict Princeton ZLab Figure Standard + Complete Croissant 1.0 Manifest):
  - Exports vector .pdf (for paper), vector .svg (for website), and 240-DPI .png (for GitHub/HF/Social).
  - Enforces Arial/Helvetica sans-serif, pure #000000 ink & borders, axes.axisbelow=True, manual round
    Y-axis ticks, sentence-case labels, ZLab colorblind-safe palette (#1b76d2, #dc8969, #483e8c, #000000),
    unbolded direct scatter callouts without redundant bottom legends, 3-seed error bars, and the
    downstream T8 codebook-mutation & refresh panel.
  - Emits complete Croissant 1.0 JSON-LD covering items, interactions, and all 8 reference SID tables
    per domain with zero orphaned FileObjects and explicit RAI survivorship/licensing disclosures.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

REPO_ROOT = str(Path(__file__).resolve().parents[1])
DATA_ROOT = os.path.join(REPO_ROOT, "data")
RESULTS_ROOT = os.path.join(REPO_ROOT, "results")
FIG_ROOT = os.path.join(REPO_ROOT, "figures")
os.makedirs(FIG_ROOT, exist_ok=True)

DOMAINS = ["fashion", "media", "knowledge"]
DOMAIN_TITLES = {
    "fashion": "(a) Fashion (RentTheRunway, 65% churn)",
    "media": "(b) Media (IMDb releases, 36% churn)",
    "knowledge": "(c) Knowledge (OpenAlex AI 2019-2026, 55% churn)",
}

# Princeton ZLab colorblind-safe academic palette (zero red-green conflict)
PALETTE = {
    "rq_kmeans": "#7f7f7f",
    "rq_vae": "#dc8969",
    "srq_vae": "#1b76d2",
    "hybrid_sid": "#483e8c",
    "SASRec": "#666666",
    "Dense-SASRec": "#b45309",
    "TIGER-RQ": "#dc8969",
    "SIGER-SRQ": "#1b76d2",
    "MTP-Rank": "#000000",
    "Hybrid-CollabSID": "#483e8c",
}

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.95,
    "axes.axisbelow": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.default": "regular",
    "text.color": "#000000",
    "axes.labelcolor": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "font.size": 10.2,
    "axes.titlesize": 11.0,
    "axes.titleweight": "normal",
    "axes.labelsize": 10.2,
    "xtick.labelsize": 9.4,
    "ytick.labelsize": 9.4,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#000000",
    "legend.fontsize": 9.1,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_all_formats(fig, stem: str):
    for ext in ("pdf", "svg", "png"):
        out = os.path.join(FIG_ROOT, f"{stem}.{ext}")
        kwargs = {"bbox_inches": "tight", "facecolor": "#FFFFFF"}
        if ext == "png":
            kwargs["dpi"] = 240
        fig.savefig(out, **kwargs)
    print(f"Saved {stem}.{{pdf,svg,png}}")


def plot_fig1_codebook_drift(p2: dict):
    """3-panel landscape collision drift trajectory T4..T12 comparing Frozen-T4 vs Periodic Refit-T8."""
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.35), sharey=False)
    windows = list(range(4, 13))

    method_specs = [
        ("rq_kmeans", "RQ-KMeans (frozen T4)", "-", "o", 1.9),
        ("rq_vae", "RQ-VAE (frozen T4)", "-", "s", 2.1),
        ("srq_vae", "SRQ-VAE / SIGER (frozen T4)", "-", "^", 2.4),
        ("hybrid_sid", "Hybrid Collab-SID (frozen T4)", "-", "D", 2.0),
    ]

    for ax, dom in zip(axes, DOMAINS):
        methods = p2[dom]["methods"]
        all_y = []
        for key, label, ls, mk, lw in method_specs:
            traj = methods[f"{key}_frozenT4"]["trajectory"]
            ys = [r["cum_collision_pct"] for r in traj]
            all_y.extend(ys)
            ax.plot(windows, ys, linestyle=ls, marker=mk, markersize=5.0, linewidth=lw,
                    color=PALETTE[key], label=label)

        # Include periodic T8 refit curves for Hybrid Collab-SID (biggest recovery!) and SRQ-VAE
        for key, short_lbl in [
            ("hybrid_sid", "Hybrid Collab-SID (refit T8)"),
            ("srq_vae", "SRQ-VAE (refit T8)"),
        ]:
            traj_r = methods[f"{key}_refitT8"]["trajectory"]
            xs_r = [r["window"] for r in traj_r if r["window"] >= 8]
            ys_r = [r["cum_collision_pct"] for r in traj_r if r["window"] >= 8]
            all_y.extend(ys_r)
            ax.plot(xs_r, ys_r, linestyle="--", marker="x", markersize=5.5, linewidth=1.8,
                    color=PALETTE[key], label=short_lbl)

        # Clean round Y-axis ticks (ZLab §5.2)
        y_min = max(0, int(math.floor(min(all_y) / 10.0) * 10))
        y_max = int(math.ceil((max(all_y) + 2.0) / 10.0) * 10)
        step = 5 if (y_max - y_min) <= 25 else 10
        ax.set_ylim(y_min, y_max)
        ax.yaxis.set_major_locator(MultipleLocator(step))

        ax.axvline(8, color="#000000", linestyle=":", linewidth=1.0)
        ax.text(8.12, y_min + 0.05 * (y_max - y_min), "T8 refit", fontsize=8.8, color="#000000")
        ax.set_title(DOMAIN_TITLES[dom], pad=8)
        ax.set_xlabel("Chronological window (T4 freeze to T12)")
        ax.set_xticks(windows)
        ax.set_xticklabels([f"T{w}" for w in windows])
        ax.grid(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Cumulative SID collision rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05),
                     framealpha=1.0, columnspacing=1.6)
    leg.get_frame().set_linewidth(0.8)
    plt.tight_layout(rect=[0.0, 0.11, 1.0, 1.0])
    save_all_formats(fig, "fig1_codebook_drift")
    plt.close(fig)


def place_non_overlapping_labels(ax, points, x_lim, y_lim):
    """Deterministic greedy Repulsion / Candidate-Offset placer in normalized axes coordinates."""
    x0, x1 = x_lim
    y0, y1 = y_lim
    xw = x1 - x0 + 1e-9
    yw = y1 - y0 + 1e-9

    candidates = [
        (10, 8, "left", "bottom"),
        (10, -10, "left", "top"),
        (-10, 8, "right", "bottom"),
        (-10, -10, "right", "top"),
        (0, 12, "center", "bottom"),
        (0, -14, "center", "top"),
        (14, 0, "left", "center"),
        (-14, 0, "right", "center"),
    ]
    placed_rects = []  # (cx, cy, hw, hh) in normalized axes space
    for mn, x, y, text_str, color in sorted(points, key=lambda t: (t[2], t[1])):
        nx = (x - x0) / xw
        ny = (y - y0) / yw
        hw, hh = 0.145, 0.085
        best = None
        best_score = -1e9
        for dx, dy, ha, va in candidates:
            ox = (0.03 + hw) if ha == "left" else (-(0.03 + hw) if ha == "right" else 0.0)
            oy = (0.03 + hh) if va == "bottom" else (-(0.03 + hh) if va == "top" else 0.0)
            cx, cy = nx + ox, ny + oy
            # Keep strictly inside axes frame
            pen = 0.0
            if cx - hw < 0.02:
                pen -= 4.0 * (0.02 - (cx - hw))
            if cx + hw > 0.98:
                pen -= 4.0 * ((cx + hw) - 0.98)
            if cy - hh < 0.02:
                pen -= 4.0 * (0.02 - (cy - hh))
            if cy + hh > 0.98:
                pen -= 4.0 * ((cy + hh) - 0.98)
            # Penalize overlap with existing boxes and data markers
            min_clear = 1.5
            for px, py, phw, phh in placed_rects:
                gap_x = abs(cx - px) - (hw + phw)
                gap_y = abs(cy - py) - (hh + phh)
                overlap = max(gap_x, gap_y)
                min_clear = min(min_clear, overlap)
            for _, mx, my, _, _ in points:
                mnx, mny = (mx - x0) / xw, (my - y0) / yw
                if abs(cx - mnx) < hw and abs(cy - mny) < hh:
                    pen -= 1.2
            score = min_clear + pen
            if score > best_score:
                best_score = score
                best = (dx, dy, ha, va, cx, cy)
        dx, dy, ha, va, cx, cy = best
        placed_rects.append((cx, cy, hw, hh))
        ax.annotate(
            text_str,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8.5,
            fontweight="normal",
            color="#000000",
            arrowprops=dict(arrowstyle="-", color="#000000", lw=0.75),
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec=color, lw=1.0),
        )


def plot_fig2_head_vs_cold_pareto(p3: dict):
    """3-panel landscape Head-Repeat NDCG@10 vs Day-0 Cold Recall@10 Pareto frontier (x100 scale, 3-seed std)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.35))
    model_order = ["SASRec", "Dense-SASRec", "TIGER-RQ", "SIGER-SRQ", "MTP-Rank", "Hybrid-CollabSID"]
    markers = {
        "SASRec": "X",
        "Dense-SASRec": "P",
        "TIGER-RQ": "s",
        "SIGER-SRQ": "^",
        "MTP-Rank": "o",
        "Hybrid-CollabSID": "D",
    }

    manual_offsets = {
        "fashion": {
            "Dense-SASRec": (12, 6, "left", "bottom"),
            "MTP-Rank": (-4, 16, "center", "bottom"),
            "SASRec": (0, -14, "center", "top"),
            "Hybrid-CollabSID": (0, 30, "center", "bottom"),
            "SIGER-SRQ": (-4, -14, "center", "top"),
            "TIGER-RQ": (4, 16, "center", "bottom"),
        },
        "media": {
            "Dense-SASRec": (12, 8, "left", "bottom"),
            "MTP-Rank": (0, 14, "center", "bottom"),
            "Hybrid-CollabSID": (-14, 0, "right", "center"),
            "TIGER-RQ": (-10, 18, "right", "bottom"),
            "SIGER-SRQ": (14, 10, "left", "bottom"),
            "SASRec": (-10, -10, "right", "top"),
        },
        "knowledge": {
            "Dense-SASRec": (12, 8, "left", "bottom"),
            "MTP-Rank": (12, 6, "left", "bottom"),
            "Hybrid-CollabSID": (-14, 8, "right", "bottom"),
            "TIGER-RQ": (0, 15, "center", "bottom"),
            "SIGER-SRQ": (12, 8, "left", "bottom"),
            "SASRec": (-12, 10, "right", "bottom"),
        },
    }
    domain_limits = {
        "fashion": ((0.95, 3.65), (-0.18, 0.82)),
        "media": ((0.55, 4.35), (-0.52, 3.85)),
        "knowledge": ((-0.15, 6.35), (-0.22, 2.35)),
    }

    for ax, dom in zip(axes, DOMAINS):
        dm = p3[dom]
        xs, ys = [], []
        pts = []
        for mn in model_order:
            r = dm[mn]
            x = 100.0 * r["cohorts"]["head_repeat"]["ndcg10"]
            x_err = 100.0 * r["cohorts"]["head_repeat"]["ndcg10_std"]
            y = 100.0 * r["cohorts"]["day0_cold"]["recall10"]
            y_err = 100.0 * r["cohorts"]["day0_cold"]["recall10_std"]
            lat = r["latency_p99_ms"]
            xs.append(x)
            ys.append(y)
            ax.errorbar(
                x, y, xerr=x_err, yerr=y_err, fmt="none",
                ecolor=PALETTE[mn], elinewidth=0.9, capsize=2.2, zorder=3,
            )
            ax.scatter(
                x, y, s=95, color=PALETTE[mn], marker=markers[mn],
                edgecolors="#000000", linewidths=0.8, zorder=4,
            )
            pts.append((mn, x, y, f"{mn}\n({lat:.1f} ms)", PALETTE[mn]))

        if dom in domain_limits:
            x_lim, y_lim = domain_limits[dom]
        else:
            x_span = max(xs) - min(xs) + 0.2
            y_span = max(ys) - min(ys) + 0.1
            x_lim = (max(-0.15, min(xs) - 0.28 * x_span), max(xs) + 0.34 * x_span)
            y_lim = (max(-0.08, min(ys) - 0.24 * y_span), max(ys) + 0.32 * y_span)
        ax.set_xlim(*x_lim)
        ax.set_ylim(*y_lim)

        if dom in manual_offsets:
            for mn, x, y, text_str, color in pts:
                dx, dy, ha, va = manual_offsets[dom][mn]
                ax.annotate(
                    text_str,
                    xy=(x, y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    va=va,
                    fontsize=8.5,
                    fontweight="normal",
                    color="#000000",
                    arrowprops=dict(arrowstyle="-", color="#000000", lw=0.75),
                    bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec=color, lw=1.0),
                )
        else:
            place_non_overlapping_labels(ax, pts, x_lim, y_lim)

        ax.set_title(DOMAIN_TITLES[dom], pad=8)
        ax.set_xlabel("Head-repeat NDCG@10 (x100)")
        ax.grid(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Day-0 cold Recall@10 (x100)")
    # ZLab §1 & §4.3: Direct point labels eliminate redundant bottom color-dot legend!
    plt.tight_layout()
    save_all_formats(fig, "fig2_head_vs_cold_pareto")
    plt.close(fig)


def plot_fig3_orthogonality_and_latency(p2: dict, p3: dict, t8: dict):
    """3-panel diagnostic row: (a) Residual coupling; (b) T8 codebook mutation vs refresh; (c) P99 decode latency."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.25))
    x = np.arange(len(DOMAINS))
    dom_short = ["Fashion", "Media", "Knowledge"]

    # Panel (a): Mean |cos(e_l, r_{l+1})|
    tok_keys = [("rq_kmeans", "RQ-KMeans"), ("rq_vae", "RQ-VAE (λ=1)"), ("srq_vae", "SRQ-VAE / SIGER")]
    w1 = 0.25
    max_orth = 0.0
    for idx, (tk, lbl) in enumerate(tok_keys):
        vals = [p2[d]["methods"][f"{tk}_frozenT4"]["mean_abs_cos_orth_all"] for d in DOMAINS]
        max_orth = max(max_orth, max(vals))
        bars = ax1.bar(x + (idx - 1) * w1, vals, width=w1, color=PALETTE[tk], label=lbl,
                       edgecolor="#000000", linewidth=0.7)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}",
                     ha="center", va="bottom", fontsize=8.8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(dom_short)
    ax1.set_ylabel(r"Mean residual coupling $|cos(e_l, r_{l+1})|$")
    ax1.set_title("(a) Scale-aware orthogonal projection", pad=8)
    y1_top = round(math.ceil((max_orth * 1.28) / 0.02) * 0.02, 2)
    ax1.set_ylim(0, max(0.10, y1_top))
    ax1.yaxis.set_major_locator(MultipleLocator(0.02))
    ax1.grid(True, axis="y")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.6)

    # Panel (b): T8 Codebook-Mutation Breakage vs Lifecycle Refresh on SIGER-SRQ (T9..T12 Overall NDCG@10 x100)
    reg_specs = [
        ("frozenT4_code_frozenT4_model", "Frozen code + frozen model", "#7f7f7f"),
        ("refitT8_code_frozenT4_model", "Refit T8 code + frozen model", "#dc8969"),
        ("frozenT4_code_retrainT8_model", "Frozen code + retrained T8", "#1b76d2"),
        ("refitT8_code_retrainT8_model", "Refit T8 code + retrained T8", "#483e8c"),
    ]
    w2 = 0.19
    max_n = 0.0
    for idx, (rk, rlbl, col) in enumerate(reg_specs):
        vals = [100.0 * t8[d]["SIGER-SRQ"][rk]["overall_ndcg10"] for d in DOMAINS]
        max_n = max(max_n, max(vals))
        bars = ax2.bar(x + (idx - 1.5) * w2, vals, width=w2, color=col, label=rlbl,
                       edgecolor="#000000", linewidth=0.7)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.02 * max(0.5, max_n), f"{v:.2f}",
                     ha="center", va="bottom", fontsize=8.2)

    ax2.set_xticks(x)
    ax2.set_xticklabels(dom_short)
    ax2.set_ylabel("T9-T12 overall NDCG@10 (x100)")
    ax2.set_title("(b) T8 codebook mutation vs. joint refresh", pad=8)
    ax2.set_ylim(0, max(0.5, max_n * 1.35))
    ax2.grid(True, axis="y")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=8.1)

    # Panel (c): Warmed-up Single-Query P99 Decode Latency (ms)
    lat_models = ["SASRec", "Dense-SASRec", "MTP-Rank", "SIGER-SRQ"]
    w3 = 0.19
    max_lat = 0.0
    for idx, mn in enumerate(lat_models):
        vals = [p3[d][mn]["latency_p99_ms"] for d in DOMAINS]
        max_lat = max(max_lat, max(vals))
        bars = ax3.bar(x + (idx - 1.5) * w3, vals, width=w3, color=PALETTE[mn], label=mn,
                       edgecolor="#000000", linewidth=0.7)
        for b, v in zip(bars, vals):
            ax3.text(b.get_x() + b.get_width() / 2, v + 0.02 * max(1.0, max_lat), f"{v:.1f}",
                     ha="center", va="bottom", fontsize=8.5)

    ax3.set_xticks(x)
    ax3.set_xticklabels(dom_short)
    ax3.set_ylabel("Single-query P99 decode latency (ms)")
    ax3.set_title("(c) Parallel MTP-Rank vs. GPU trie beam search", pad=8)
    y3_top = int(math.ceil((max_lat * 1.30) / 2.0) * 2)
    ax3.set_ylim(0, max(4, y3_top))
    ax3.yaxis.set_major_locator(MultipleLocator(2 if y3_top <= 12 else 4))
    ax3.grid(True, axis="y")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="upper right", fontsize=8.4)

    plt.tight_layout()
    save_all_formats(fig, "fig3_orthogonality_and_latency")
    plt.close(fig)


def generate_croissant(summary: dict):
    """Build complete Croissant 1.0 + RAI JSON-LD manifest with zero orphaned FileObjects."""
    distributions = []
    record_sets = []

    sid_files = [
        f"sids_{m}_{reg}.parquet"
        for m in ("rq_kmeans", "rq_vae", "srq_vae", "hybrid_sid")
        for reg in ("frozenT4", "refitT8")
    ]

    for dom in DOMAINS:
        d_dir = os.path.join(DATA_ROOT, dom)
        file_specs = [
            ("items.parquet", "application/vnd.apache.parquet", f"Zero-leakage launch-day catalog metadata for {dom}."),
            ("interactions.parquet", "application/vnd.apache.parquet", f"Timestamp-atomic 12-window causal interactions for {dom}."),
            ("eligible_catalogs.json", "application/json", f"Cumulative active catalog item masks per window for {dom}."),
            ("embeddings_fp16.npy", "application/octet-stream", f"Precomputed 384d BAAI/bge-small-en-v1.5 FP16 vectors for {dom}."),
        ] + [
            (sf, "application/vnd.apache.parquet", f"Reference 3-level Semantic IDs ({sf}) for {dom}.")
            for sf in sid_files
        ]

        for fname, mime, desc in file_specs:
            fpath = os.path.join(d_dir, fname)
            rel_path = f"data/{dom}/{fname}"
            fid = f"{dom}_{fname.replace('.', '_')}"
            distributions.append({
                "@type": "cr:FileObject",
                "@id": fid,
                "name": rel_path,
                "description": desc,
                "contentUrl": f"https://huggingface.co/datasets/rishabhmisra/driftsid-bench/resolve/main/{rel_path}",
                "encodingFormat": mime,
                "sha256": sha256_file(fpath),
                "contentSize": f"{os.path.getsize(fpath)} B",
            })

        # 1. Interactions RecordSet
        record_sets.append({
            "@type": "cr:RecordSet",
            "@id": f"{dom}_interactions_records",
            "name": f"{dom}_interactions",
            "description": f"{summary[dom]['interactions_total']:,} causal interactions for {dom}.",
            "field": [
                {"@type": "cr:Field", "@id": f"{dom}_inter/{col}", "name": col, "dataType": dtype,
                 "source": {"fileObject": {"@id": f"{dom}_interactions_parquet"}, "extract": {"column": col}}}
                for col, dtype in [
                    ("user_idx", "sc:Integer"), ("item_idx", "sc:Integer"),
                    ("user_id", "sc:Text"), ("item_id", "sc:Text"),
                    ("timestamp", "sc:DateTime"), ("window", "sc:Integer"),
                    ("item_first_seen_window", "sc:Integer"), ("cohort", "sc:Text"),
                ]
            ],
        })

        # 2. Items RecordSet
        record_sets.append({
            "@type": "cr:RecordSet",
            "@id": f"{dom}_items_records",
            "name": f"{dom}_items",
            "description": f"{summary[dom]['items_total']:,} launch-day catalog items for {dom}.",
            "field": [
                {"@type": "cr:Field", "@id": f"{dom}_items/{col}", "name": col, "dataType": dtype,
                 "source": {"fileObject": {"@id": f"{dom}_items_parquet"}, "extract": {"column": col}}}
                for col, dtype in [
                    ("item_idx", "sc:Integer"), ("item_id", "sc:Text"),
                    ("title", "sc:Text"), ("category", "sc:Text"),
                    ("semantic_text", "sc:Text"), ("first_seen_window", "sc:Integer"),
                    ("last_seen_window", "sc:Integer"), ("is_pre_cutoff", "sc:Boolean"),
                ]
            ],
        })

        # 3. Reference SID RecordSets across all 8 tokenizer/regime Parquet tables
        for sf in sid_files:
            stem = sf.replace(".parquet", "")
            fid = f"{dom}_{sf.replace('.', '_')}"
            record_sets.append({
                "@type": "cr:RecordSet",
                "@id": f"{dom}_{stem}_records",
                "name": f"{dom}_{stem}",
                "description": f"Reference Semantic-ID table {sf} for {dom}.",
                "field": [
                    {"@type": "cr:Field", "@id": f"{dom}_{stem}/{col}", "name": col, "dataType": dtype,
                     "source": {"fileObject": {"@id": fid}, "extract": {"column": col}}}
                    for col, dtype in [
                        ("item_idx", "sc:Integer"), ("item_id", "sc:Text"),
                        ("c1", "sc:Integer"), ("c2", "sc:Integer"), ("c3", "sc:Integer"),
                        ("b1", "sc:Integer"), ("b2", "sc:Integer"), ("b3", "sc:Integer"),
                        ("sid", "sc:Text"),
                    ]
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
            "scale-aware residual orthogonality, codebook-mutation breakage, head-vs-cold trade-offs, "
            "and decode latency in generative recommender systems."
        ),
        "conformsTo": "http://mlcommons.org/croissant/1.0",
        "version": "1.1.0",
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
            "Croissant",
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
            "Compiled from permissively licensed public datasets: RentTheRunway (CC BY 4.0, Misra et al. RecSys 2018), "
            "IMDb Movie Reviews & Metadata (CC BY 4.0 academic release, Misra 2019; downstream users should respect "
            "IMDb non-commercial research terms where applicable), and OpenAlex Artificial Intelligence Works 2019-2026 (CC0-1.0)."
        ),
        "rai:dataPreprocessingProtocol": (
            "Timestamp-atomic 12-window chronological partitioning (max(ts in T_k) < min(ts in T_{k+1})). "
            "Fashion launch-day text excludes biometric user body types and derives strictly from intrinsic catalog "
            "attributes and held-out non-benchmark users at <= launch timestamp (0% active target-review leakage). "
            "Knowledge citations enforce strict temporal causality (cited_pub_date < citing_pub_date)."
        ),
        "rai:dataUseCases": (
            "Evaluating Semantic-ID tokenizers (RQ-KMeans, RQ-VAE, SRQ-VAE/SIGER, Hybrid Collab-SID), continuous "
            "dense semantic retrieval (Dense-SASRec), and generative sequential recommenders under multi-year catalog drift."
        ),
        "rai:dataLimitations": (
            "1) Catalog sizes (1.5K-5.5K items/domain) pair with proportional codebooks K in {16, 24} (N/K^3 ~ 0.38-0.40) "
            "for single-GPU reproducibility rather than billion-parameter foundation checkpoints. "
            "2) OpenAlex quarterly sampling sorts by cumulative citation count, introducing citation survivorship bias in earlier windows. "
            "3) All user identifiers are pseudonymized keys with zero raw PII."
        ),
        "distribution": distributions,
        "recordSet": record_sets,
    }

    out = os.path.join(REPO_ROOT, "croissant.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(croissant, f, indent=2)
    print("Saved complete Croissant 1.0 manifest:", out)


def main():
    with open(os.path.join(DATA_ROOT, "benchmark_summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(os.path.join(RESULTS_ROOT, "phase2_tokenizer_drift_all.json"), "r", encoding="utf-8") as f:
        p2 = json.load(f)
    with open(os.path.join(RESULTS_ROOT, "phase3_recommender_eval_all.json"), "r", encoding="utf-8") as f:
        p3 = json.load(f)
    with open(os.path.join(RESULTS_ROOT, "phase3_t8_lifecycle_all.json"), "r", encoding="utf-8") as f:
        t8 = json.load(f)

    plot_fig1_codebook_drift(p2)
    plot_fig2_head_vs_cold_pareto(p3)
    plot_fig3_orthogonality_and_latency(p2, p3, t8)
    generate_croissant(summary)
    print("=== PHASE 4 (v2) ZLAB FIGURES & CROISSANT 1.0 COMPLETE ===")


if __name__ == "__main__":
    main()
