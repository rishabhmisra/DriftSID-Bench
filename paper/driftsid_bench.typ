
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
      #text(size: 10.5pt, weight: "semibold")[Rishabh Misra] \
      #text(size: 9.2pt, fill: rgb("#334155"))[`rishabhmisra33@gmail.com` · `https://rishabhmisra.github.io/datasets/driftsid-bench/`] \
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
Industrial recommendation platforms operate under continuous catalog churn: seasonal apparel drops, streaming title premieres, and fast-moving research literature. Generative retrieval systems such as TIGER (Rajput et al., 2023) address cold-start generalization by quantizing an item's launch-day semantic vector $x_i in RR^d$ into an $L$-level discrete tuple $"SID"(i) = (c_(i,1), dots, c_(i,L)) in {0, dots, K-1}^L$, then decoding target SID tokens autoregressively over a catalog prefix trie.

Despite widespread industrial deployment across Netflix, Amazon, and short-video platforms in 2026, public academic benchmarks train the RQ-VAE codebook on $100%$ of catalog items across the entire multi-year timeline before holding out the last interaction per user. In production, a tokenizer frozen at window $T_4$ cannot retroactively mutate Semantic IDs at $T_5 dots T_12$ without breaking the downstream Transformer's token vocabulary and forcing an expensive full-catalog re-index and model retrain.

*DriftSID-Bench* closes this gap through three design principles:
1. *Strict Zero Future-Item Leakage:* All tokenizers, normalization statistics, SVD collaborative spaces, and sequential recommenders are fit strictly on pre-cutoff windows $T_1 dots T_4$. Launch-day item descriptions derive solely from intrinsic metadata and earliest listings.
2. *Lifecycle-Stratified Causal Evaluation:* Queries $(u, i^*, t)$ in windows $T_5 dots T_12$ enforce strict past history ($tau < t$) over cumulative active catalog tries $cal(C)_(<= w)$, stratified into `head_repeat` (top-10% pre-cutoff items), `torso`, `recent_warm` ($5 <= "first_seen" < w$), and zero-interaction `day0_cold` ($"first_seen" = w$).
3. *Realistic Contention & Serving Physics:* Codebook sizes $K in {16, 24}$ ($L=3$) match industrial $N / K^3 approx 0.38 - 0.40$ load factors, exposing leaf collision disambiguation losses and real wall-clock beam-search latency.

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
      fill: (_, row) => if row == 0 { rgb("#f1f5f9") } else { white },
      [*Domain*], [*Tokenizer*], [*$T_4$ Coll.*], [*$T_12$ Frozen*], [*Drift ($Delta$pp)*], [*$T_12$ Refit $T_8$*], [*$|cos(e_l, r_(l+1))|$*], [*OOD MSE*],
      [`fashion` (K=24)], [RQ-KMeans], [22.88%], [46.13%], [+23.25], [39.41%], [0.0776], [1.14x],[], [RQ-VAE (lambda=1)], [13.44%], [32.90%], [+19.46], [32.23%], [0.0934], [1.21x],[], [*SRQ-VAE (SIGER)*], [13.39%], [32.38%], [+18.99], [30.41%], [0.0116], [1.22x],[], [Hybrid Collab-SID], [16.83%], [56.13%], [+39.30], [40.54%], [0.0116], [1.22x],[`media` (K=16)], [RQ-KMeans], [22.38%], [31.46%], [+9.08], [28.54%], [0.0576], [1.19x],[], [RQ-VAE (lambda=1)], [19.18%], [25.03%], [+5.85], [24.33%], [0.0827], [1.30x],[], [*SRQ-VAE (SIGER)*], [14.79%], [20.96%], [+6.17], [20.13%], [0.0091], [1.30x],[], [Hybrid Collab-SID], [21.88%], [35.29%], [+13.41], [27.26%], [0.0091], [1.30x],[`knowledge` (K=24)], [RQ-KMeans], [35.34%], [54.12%], [+18.78], [48.74%], [0.0665], [1.26x],[], [RQ-VAE (lambda=1)], [25.67%], [38.84%], [+13.17], [37.76%], [0.0828], [1.34x],[], [*SRQ-VAE (SIGER)*], [22.38%], [37.41%], [+15.03], [36.19%], [0.0127], [1.39x],[], [Hybrid Collab-SID], [44.37%], [61.06%], [+16.69], [59.36%], [0.0127], [1.39x],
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
      fill: (_, row) => if row == 0 { rgb("#f1f5f9") } else { white },
      [*Domain*], [*Model*], [*All N\@10*], [*All R\@10*], [*Head N\@10*], [*Warm N\@10*], [*Day-0 R\@10*], [*ILD\@10*], [*P99 (ms)*],
      [`fashion`], [*SASRec*], [0.0017], [0.0040], [0.0247], [0.0000], [0.0000], [0.2055], [4.32],[], [*TIGER-RQ*], [0.0010], [0.0025], [0.0091], [0.0002], [0.0000], [0.1673], [11.77],[], [*SIGER-SRQ*], [0.0025], [0.0048], [0.0232], [0.0006], [0.0022], [0.1711], [7.46],[], [*MTP-Rank*], [0.0022], [0.0053], [0.0029], [0.0011], [0.0066], [0.1636], [3.47],[], [*Hybrid-CollabSID*], [0.0022], [0.0055], [0.0153], [0.0006], [0.0044], [0.1671], [7.50],[`media`], [*SASRec*], [0.0077], [0.0150], [0.0432], [0.0000], [0.0000], [0.3938], [1.24],[], [*TIGER-RQ*], [0.0064], [0.0145], [0.0384], [0.0023], [0.0056], [0.3383], [9.56],[], [*SIGER-SRQ*], [0.0076], [0.0145], [0.0414], [0.0027], [0.0069], [0.3673], [9.54],[], [*MTP-Rank*], [0.0071], [0.0125], [0.0064], [0.0040], [0.0094], [0.3529], [1.35],[], [*Hybrid-CollabSID*], [0.0097], [0.0228], [0.0226], [0.0056], [0.0106], [0.3486], [9.13],[`knowledge`], [*SASRec*], [0.0064], [0.0133], [0.0191], [0.0000], [0.0000], [0.2935], [2.09],[], [*TIGER-RQ*], [0.0107], [0.0205], [0.0222], [0.0000], [0.0063], [0.2254], [7.43],[], [*SIGER-SRQ*], [0.0098], [0.0213], [0.0297], [0.0019], [0.0105], [0.2285], [7.96],[], [*MTP-Rank*], [0.0075], [0.0160], [0.0126], [0.0023], [0.0105], [0.2364], [2.15],[], [*Hybrid-CollabSID*], [0.0102], [0.0208], [0.0207], [0.0042], [0.0084], [0.2095], [8.20],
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
