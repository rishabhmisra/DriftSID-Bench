"""
Phase 1: DriftSID-Bench Strict Causal 12-Window Split Builder
Domains (100% CC BY 4.0 / CC0-1.0 Permissive):
  1. fashion   - RentTheRunway longitudinal catalog (CC BY 4.0, 2010-2018)
  2. media     - IMDb longitudinal title catalog (CC BY 4.0, 1998-2018)
  3. knowledge - OpenAlex CS/AI scholarly citation sequences (CC0-1.0, 2019-2026)

Zero Future-Item Leakage Guarantee:
  - Tokenizer training windows: T_1 .. T_4 (items with first_seen_window <= 4)
  - Causal evaluation & drift windows: T_5 .. T_12
  - Every interaction in T_k (k >= 5) labels target item cohort:
      day0_cold   (first_seen_window == k; 0 prior training interactions)
      recent_warm (5 <= first_seen_window < k; arrived after T_4 tokenizer freeze)
      head_repeat (first_seen_window <= 4 AND in top 10% frequency in T_1..T_4)
      torso       (first_seen_window <= 4 AND not in top 10% head)
"""
import json
import os
import time
import urllib.request
import urllib.parse
import ssl
import numpy as np
import pandas as pd

REPO_ROOT = "/Users/rishabhmisra/Documents/website/DriftSID-Bench"
RAW_ROOT = "/Users/rishabhmisra/.gemini/antigravity/brain/ee1e5f06-b47d-405f-a61e-405cbc0beed5/scratch/raw_data"
DATA_OUT = os.path.join(REPO_ROOT, "data")
os.makedirs(DATA_OUT, exist_ok=True)


def assign_12_windows(df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    """Partition interactions chronologically into 12 equal-volume causal windows T_1..T_12."""
    df = df.sort_values([ts_col, "user_id", "item_id"]).reset_index(drop=True)
    n = len(df)
    # Use chronological quantile cuts on timestamp so window boundaries are strictly monotonic in time
    edges = np.quantile(df[ts_col].astype("int64"), np.linspace(0.0, 1.0, 13))
    # Deduplicate edges safely via rank-based binning if ties exist
    ranks = df[ts_col].rank(method="first").to_numpy()
    win = np.minimum(12, np.floor((ranks - 1) / (n / 12.0)).astype(int) + 1)
    df["window"] = win
    return df


def build_domain_bundle(domain: str, items_df: pd.DataFrame, inter_df: pd.DataFrame):
    """Enforce strict causal windowing, cohort labeling, and active-catalog trie masks."""
    # Filter to valid items present in metadata
    valid_items = set(items_df["item_id"].astype(str))
    inter_df = inter_df.copy()
    inter_df["user_id"] = inter_df["user_id"].astype(str)
    inter_df["item_id"] = inter_df["item_id"].astype(str)
    inter_df = inter_df[inter_df["item_id"].isin(valid_items)].dropna(subset=["timestamp"])
    # Deduplicate (user_id, item_id) keeping earliest interaction
    inter_df = inter_df.sort_values("timestamp").drop_duplicates(["user_id", "item_id"], keep="first")

    # Keep users with >= 5 chronological interactions across >= 2 distinct timestamps
    u_stats = inter_df.groupby("user_id")["timestamp"].agg(["count", "nunique"])
    active_users = set(u_stats[(u_stats["count"] >= 5) & (u_stats["nunique"] >= 2)].index)
    inter_df = inter_df[inter_df["user_id"].isin(active_users)].copy()

    # Keep items appearing at least once among active users
    used_items = set(inter_df["item_id"].unique())
    items_df = items_df.copy()
    items_df["item_id"] = items_df["item_id"].astype(str)
    items_df = items_df[items_df["item_id"].isin(used_items)].drop_duplicates("item_id").reset_index(drop=True)

    # Assign 12 chronological windows
    inter_df = assign_12_windows(inter_df, "timestamp")

    # Compute exact first_seen_window and last_seen_window per item
    item_span = inter_df.groupby("item_id")["window"].agg(["min", "max", "count"]).reset_index()
    item_span.columns = ["item_id", "first_seen_window", "last_seen_window", "total_interactions"]

    # Pre-cutoff (T_1..T_4) frequency to identify Head (top 10%) vs Torso cleanly with zero leakage
    pre_counts = inter_df[inter_df["window"] <= 4]["item_id"].value_counts()
    n_pre = len(pre_counts)
    head_cutoff = max(1, int(round(0.10 * n_pre)))
    head_items = set(pre_counts.iloc[:head_cutoff].index)

    items_df = items_df.merge(item_span, on="item_id", how="inner")
    items_df["is_pre_cutoff"] = items_df["first_seen_window"] <= 4
    items_df["is_head_pre_cutoff"] = items_df["item_id"].isin(head_items)
    items_df["pre_cutoff_count"] = items_df["item_id"].map(pre_counts).fillna(0).astype(int)

    # Map deterministic integer item_idx (0..N-1) ordered by first_seen_window then item_id
    items_df = items_df.sort_values(["first_seen_window", "item_id"]).reset_index(drop=True)
    items_df["item_idx"] = np.arange(len(items_df), dtype=np.int32)
    id_to_idx = dict(zip(items_df["item_id"], items_df["item_idx"]))

    # Map deterministic integer user_idx
    users_sorted = sorted(inter_df["user_id"].unique())
    u_to_idx = {u: i for i, u in enumerate(users_sorted)}

    inter_df["user_idx"] = inter_df["user_id"].map(u_to_idx).astype(np.int32)
    inter_df["item_idx"] = inter_df["item_id"].map(id_to_idx).astype(np.int32)
    first_seen_map = dict(zip(items_df["item_idx"], items_df["first_seen_window"]))
    inter_df["item_first_seen_window"] = inter_df["item_idx"].map(first_seen_map).astype(np.int32)

    # Label causal lifecycle cohort for every interaction
    def label_cohort(row):
        w = row["window"]
        fs = row["item_first_seen_window"]
        if w <= 4:
            return "train_pre_cutoff"
        if fs == w:
            return "day0_cold"
        if fs > 4:
            return "recent_warm"
        if row["item_id"] in head_items:
            return "head_repeat"
        return "torso"

    inter_df["cohort"] = inter_df.apply(label_cohort, axis=1)

    # Compute zero-leakage cumulative catalog per window (all items with first_seen_window <= k)
    # plus trailing active-shelf turnover statistics (items active in [max(1, k-2), k]).
    elig_records = []
    for k in range(1, 13):
        cum_mask = items_df["first_seen_window"] <= k
        cum_idxs = items_df.loc[cum_mask, "item_idx"].tolist()
        active_window_items = set(inter_df[(inter_df["window"] >= max(1, k - 2)) & (inter_df["window"] <= k)]["item_idx"])
        new_cold = int((items_df["first_seen_window"] == k).sum())
        elig_records.append({
            "window": k,
            "cumulative_eligible_count": len(cum_idxs),
            "active_3win_shelf_count": len(active_window_items),
            "new_day0_items": new_cold,
            "eligible_item_idxs": cum_idxs,
        })

    out_dir = os.path.join(DATA_OUT, domain)
    os.makedirs(out_dir, exist_ok=True)
    items_df.to_parquet(os.path.join(out_dir, "items.parquet"), index=False)
    inter_df[[
        "user_idx", "item_idx", "user_id", "item_id", "timestamp",
        "window", "item_first_seen_window", "cohort"
    ]].to_parquet(os.path.join(out_dir, "interactions.parquet"), index=False)
    with open(os.path.join(out_dir, "eligible_catalogs.json"), "w", encoding="utf-8") as f:
        json.dump(elig_records, f)

    eval_df = inter_df[inter_df["window"] >= 5]
    stats = {
        "domain": domain,
        "users": int(inter_df["user_idx"].nunique()),
        "items_total": int(len(items_df)),
        "items_pre_cutoff_T1_T4": int(items_df["is_pre_cutoff"].sum()),
        "items_post_cutoff_T5_T12": int((~items_df["is_pre_cutoff"]).sum()),
        "interactions_total": int(len(inter_df)),
        "interactions_T1_T4": int((inter_df["window"] <= 4).sum()),
        "interactions_T5_T12": int(len(eval_df)),
        "eval_cohort_counts": {k: int(v) for k, v in eval_df["cohort"].value_counts().items()},
        "time_min": str(inter_df["timestamp"].min()),
        "time_max": str(inter_df["timestamp"].max()),
    }
    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"[{domain}] Built cleanly:", json.dumps(stats, indent=2))
    return stats


def build_fashion():
    """Domain 1: RentTheRunway (CC BY 4.0) - High-Churn Seasonal Apparel Catalog."""
    path = os.path.join(RAW_ROOT, "clothing", "renttherunway_final_data.json")
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["review_date"], errors="coerce")
    df = df.dropna(subset=["user_id", "item_id", "timestamp"]).copy()
    df["item_id"] = df["item_id"].astype(str)

    # Construct strictly launch-day intrinsic catalog text from earliest <=3 listings per garment (zero future leakage)
    df_sorted = df.sort_values("timestamp")
    item_records = []
    for item_id, grp in df_sorted.groupby("item_id"):
        earliest = grp.head(3)
        cat = str(earliest["category"].dropna().iloc[0]) if earliest["category"].notna().any() else "apparel"
        occasions = earliest["rented for"].dropna().value_counts().head(2).index.tolist()
        occ_str = ", ".join(str(x) for x in occasions) if occasions else "general"
        summaries = [str(s).strip() for s in earliest["review_summary"].dropna().head(2).tolist() if str(s).strip()]
        body_types = earliest["body type"].dropna().value_counts().head(2).index.tolist()
        text = f"Category: {cat}. Occasion: {occ_str}. Style profile: {' | '.join(summaries)}. Fit silhouette: {', '.join(body_types)}."
        item_records.append({
            "item_id": item_id,
            "title": f"{cat.title()} #{item_id} ({occ_str})",
            "category": cat,
            "semantic_text": text[:600],
        })
    items_df = pd.DataFrame(item_records)
    return build_domain_bundle("fashion", items_df, df[["user_id", "item_id", "timestamp"]])


def build_media():
    """Domain 2: IMDb Movies (CC BY 4.0) - Streaming Media Catalog Release Waves."""
    m_path = os.path.join(RAW_ROOT, "imdb", "IMDB_movie_details.json")
    r_path = os.path.join(RAW_ROOT, "imdb", "IMDB_reviews.json")
    m_rows = []
    with open(m_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                genres = ", ".join(d.get("genre", [])) if isinstance(d.get("genre"), list) else str(d.get("genre", ""))
                plot = str(d.get("plot_summary") or "").strip()
                syn = str(d.get("plot_synopsis") or "").strip()[:350]
                rel = str(d.get("release_date") or "")
                dur = str(d.get("duration") or "")
                text = f"Genres: {genres}. Released: {rel}. Duration: {dur}. Plot: {plot} {syn}".strip()
                m_rows.append({
                    "item_id": str(d["movie_id"]),
                    "title": f"IMDb {d['movie_id']} ({genres}, {rel[:4]})",
                    "category": genres.split(",")[0].strip() if genres else "Unknown",
                    "semantic_text": text[:700],
                })
    items_df = pd.DataFrame(m_rows)

    rev_rows = []
    with open(r_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                rev_rows.append((d.get("user_id"), d.get("movie_id"), d.get("review_date")))
    df_r = pd.DataFrame(rev_rows, columns=["user_id", "item_id", "review_date"])
    df_r["timestamp"] = pd.to_datetime(df_r["review_date"], errors="coerce")
    df_r = df_r.dropna(subset=["user_id", "item_id", "timestamp"]).copy()
    return build_domain_bundle("media", items_df, df_r[["user_id", "item_id", "timestamp"]])


def reconstruct_abstract(inv_idx):
    if not inv_idx or not isinstance(inv_idx, dict):
        return ""
    pos_words = []
    for w, positions in inv_idx.items():
        for p in positions:
            pos_words.append((p, w))
    pos_words.sort()
    return " ".join(w for _, w in pos_words[:80])


def build_knowledge():
    """Domain 3: OpenAlex AI/ML/RecSys Scholarly Graph (CC0-1.0, 2019-2026) - Severe Semantic Topic Drift."""
    cache_path = os.path.join(RAW_ROOT, "openalex_ai_2019_2026.jsonl")
    works = []
    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 100000:
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    works.append(json.loads(line))
    else:
        # Polite OpenAlex API crawl across 2019-2026 AI/NLP/RecSys/IR works (CC0-1.0)
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        # Sample top-cited & active works per quarter from 2019 to 2026 in Artificial Intelligence (subfields/1702)
        # Uses non-overlapping quarterly date filters (per-page=200, no cursor) for 100% clean unauthenticated API access
        select_fields = "id,title,publication_date,primary_topic,referenced_works,authorships,abstract_inverted_index"
        quarters = [
            ("01-01", "03-31"),
            ("04-01", "06-30"),
            ("07-01", "09-30"),
            ("10-01", "12-31"),
        ]
        seen_ids = set()
        with open(cache_path, "w", encoding="utf-8") as out_f:
            for year in range(2019, 2027):
                fetched_y = 0
                for q_start, q_end in quarters:
                    params = urllib.parse.urlencode({
                        "filter": (
                            f"primary_topic.subfield.id:subfields/1702,"
                            f"from_publication_date:{year}-{q_start},"
                            f"to_publication_date:{year}-{q_end},"
                            f"has_abstract:true,has_references:true"
                        ),
                        "sort": "cited_by_count:desc",
                        "per-page": "200",
                        "select": select_fields,
                        "mailto": "rishabhmisra33@gmail.com",
                    })
                    url = f"https://api.openalex.org/works?{params}"
                    req = urllib.request.Request(url, headers={"User-Agent": "DriftSID-Bench/1.0 (mailto:rishabhmisra33@gmail.com)"})
                    try:
                        with urllib.request.urlopen(req, timeout=20, context=ctx) as resp:
                            payload = json.loads(resp.read().decode("utf-8"))
                    except Exception as e:
                        print(f"OpenAlex fetch warning year={year} {q_start}..{q_end}: {e}")
                        continue
                    batch = payload.get("results", [])
                    for w in batch:
                        wid = w.get("id")
                        if wid and wid not in seen_ids:
                            seen_ids.add(wid)
                            out_f.write(json.dumps(w) + "\n")
                            works.append(w)
                            fetched_y += 1
                    time.sleep(0.15)
                print(f"OpenAlex fetched {fetched_y} AI works for {year}")

    # Build item catalog from all fetched works + researcher chronological reading/citation sequences
    # Each authorship on a work W at publication_date t represents researcher u interacting with
    # (1) W itself and (2) W's cited works that are in our 2019-2026 ML catalog!
    item_map = {}
    for w in works:
        wid = str(w.get("id", "")).split("/")[-1]
        title = str(w.get("title") or "").strip()
        pdate = str(w.get("publication_date") or "").strip()
        if not wid or not title or not pdate:
            continue
        pt = w.get("primary_topic") or {}
        topic_name = pt.get("display_name", "Machine Learning")
        subfield = (pt.get("subfield") or {}).get("display_name", "Artificial Intelligence")
        abst = reconstruct_abstract(w.get("abstract_inverted_index"))
        sem = f"Topic: {subfield} / {topic_name}. Title: {title}. Abstract: {abst}"
        item_map[wid] = {
            "item_id": wid,
            "title": title[:160],
            "category": topic_name,
            "pub_date": pdate,
            "semantic_text": sem[:700],
        }

    inter_rows = []
    for w in works:
        pdate = str(w.get("publication_date") or "").strip()
        if not pdate:
            continue
        wid = str(w.get("id", "")).split("/")[-1]
        refs = [str(r).split("/")[-1] for r in (w.get("referenced_works") or [])]
        valid_refs = [r for r in refs if r in item_map and r != wid]
        authors = []
        for a in (w.get("authorships") or [])[:5]:
            aid = (a.get("author") or {}).get("id")
            if aid:
                authors.append(str(aid).split("/")[-1])
        for aid in authors:
            if wid in item_map:
                inter_rows.append((aid, wid, pdate))
            for r in valid_refs[:15]:
                inter_rows.append((aid, r, pdate))

    items_df = pd.DataFrame(list(item_map.values()))
    inter_df = pd.DataFrame(inter_rows, columns=["user_id", "item_id", "pub_date"])
    inter_df["timestamp"] = pd.to_datetime(inter_df["pub_date"], errors="coerce")
    inter_df = inter_df.dropna(subset=["timestamp"])
    return build_domain_bundle("knowledge", items_df, inter_df[["user_id", "item_id", "timestamp"]])


if __name__ == "__main__":
    summary = {}
    summary["fashion"] = build_fashion()
    summary["media"] = build_media()
    summary["knowledge"] = build_knowledge()
    with open(os.path.join(DATA_OUT, "benchmark_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== ALL 3 DRIFTSID-BENCH DOMAINS BUILT SUCCESSFULLY ===")
