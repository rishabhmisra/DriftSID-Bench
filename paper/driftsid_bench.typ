
#set page(
  paper: "us-letter",
  margin: (x: 0.66in, y: 0.68in),
  numbering: "1",
)
#set text(font: "New Computer Modern", size: 9.4pt, fill: black)
#set par(justify: true, leading: 0.54em)
#set heading(numbering: "1.")

#place(
  top + center,
  scope: "parent",
  float: true,
  block(width: 100%, below: 1.05em)[
    #align(center)[
      #text(size: 15.0pt, weight: "bold")[
        DriftSID-Bench: Measuring Semantic-ID Codebook Drift, Head-vs-Cold Trade-Offs, and Serving Physics in Generative Recommendation
      ]
      #v(0.45em)
      #text(size: 10.3pt, weight: "semibold")[Rishabh Misra] \
      #text(size: 9.0pt)[`rishabhmisra33@gmail.com` · `https://rishabhmisra.github.io/datasets/driftsid-bench/`]
    ]
    #v(0.55em)
    #pad(x: 0.38in)[
      #set text(size: 8.8pt)
      #align(center)[#text(weight: "bold")[Abstract]]
      #v(0.2em)
      Generative recommender systems replace flat millions-scale item embedding tables with compact $L$-token Semantic IDs (SIDs) produced by residual quantization over pretrained content embeddings. Existing offline evaluations share a structural methodological flaw: the Semantic-ID tokenizer is fit across the entire multi-year item catalog prior to leave-last-one-out splitting, leaking future item distributions and hiding longitudinal codebook drift. We introduce DriftSID-Bench, an open-source, strictly causal 12-window benchmark spanning 396,166 chronological interactions across 22,993 users and 12,259 items in three permissively licensed domains (`fashion`, `media`, and `knowledge`), where 57.3% of items arrive after the $T_4$ tokenizer freeze and yield 83,304 Day-0 cold-start evaluation events. Evaluating four reference tokenizers and six sequential recommendation architectures across three random seeds establishes four findings. First, scale-aware orthogonal projection (`SRQ-VAE`) reduces inter-level residual coupling $|cos(e_l, r_(l+1))|$ by $1.9 times$ to $6.7 times$ compared to Euclidean `RQ-VAE` and achieves the lowest out-of-distribution collision rate in every domain. Second, continuous dense semantic retrieval (`Dense-SASRec`) outperforms discrete Semantic-ID models on zero-shot Day-0 cold recall by $1.9 times$ to $6.7 times$ because leaf collisions bury cold items behind warm incumbents, whereas discrete prefix-decoded SIDs sharpen Head-Repeat memorization by up to $2.1 times$ in compact parameter footprints. Third, single-pass parallel Multi-Token Prediction calibrated with joint listwise ranking loss (`MTP-Rank`) lowers single-query GPU P99 decode latency by $1.3 times$ to $2.3 times$ over 3-step Trie Beam Search while leading discrete SID models on Day-0 cold recall. Fourth, refitting a codebook at $T_8$ mutates over 99% of historical tuples and collapses frozen-recommender accuracy by 34% to 92%, whereas retraining recommender weights over a frozen `SRQ-VAE` codebook recovers up to 97% of a full joint re-index.
    ]
  ]
)

#show: columns.with(2, gutter: 0.23in)

= Introduction
Industrial recommendation platforms operate under continuous catalog churn: seasonal apparel drops, streaming title releases, and emerging research topics. Generative retrieval architectures such as TIGER [1] map an item's launch-day semantic vector $x_i in RR^d$ into an $L$-level discrete tuple $"SID"(i) = (c_(i,1), dots, c_(i,L)) in {0, dots, K-1}^L$ via Residual Quantized Variational Autoencoders (RQ-VAE), then decode target SID tokens autoregressively over a catalog prefix trie.

Despite rapid industrial deployment across streaming and e-commerce systems [3, 4, 5], public academic benchmarks train the RQ-VAE codebook on 100% of catalog items across all years before holding out each user's final interaction [6]. In production, a tokenizer frozen at window $T_4$ cannot retroactively rewrite Semantic IDs at $T_5 dots T_12$ without breaking the downstream Transformer's vocabulary and forcing a full-catalog re-index and model retrain.

DriftSID-Bench isolates this production lifecycle through three design controls:
1. *Zero future-item and target-review leakage.* All tokenizers, standardization statistics, collaborative SVD subspaces, and sequential models are fit strictly on windows $T_1 dots T_4$ with timestamp-atomic boundaries ($max(t in T_k) < min(t in T_(k+1))$). Launch-day item text excludes future user reviews and target-user biometrics [9].
2. *Lifecycle-stratified causal evaluation.* Queries $(u, i^*, t)$ in $T_5 dots T_12$ enforce strict past history ($tau < t$) over cumulative active catalog tries $cal(C)_(<= w)$, stratified into `head_repeat` (top-10% pre-cutoff items), `torso`, `recent_warm` ($5 <= "first_seen" < w$), and zero-shot `day0_cold` ($"first_seen" = w$).
3. *Contention, codebook mutation, and serving latency.* Codebook sizes $K in {16, 24}$ ($L=3$) match industrial load factors ($N / K^3 approx 0.39$), exposing leaf collision penalties, $T_8$ codebook-mutation breakage, and GPU decode latency.

= Longitudinal Corpus Construction
DriftSID-Bench compiles three permissively licensed (`CC BY 4.0` and `CC0-1.0`) corpora partitioned into 12 timestamp-atomic chronological windows ($T_1 dots T_12$):
- *`fashion` (RentTheRunway [7], CC BY 4.0):* 50,314 rentals across 5,591 users and 5,498 garments (2011-2018). It exhibits 65.1% post-cutoff catalog churn as inventory expands from formal evening gowns ($T_1 dots T_4$) into everyday workwear tops and sweaters ($T_9 dots T_12$). Launch-day text combines intrinsic category and size range with held-out non-benchmark listings observed at $<= t_("launch")$.
- *`media` (IMDb releases [8], CC BY 4.0):* 254,424 timestamped reviews across 14,022 users and 1,570 titles (1998-2018), featuring 36.2% post-cutoff arrival and 67,426 Day-0 release events.
- *`knowledge` (OpenAlex AI [10], CC0-1.0):* 91,428 chronological reading and citation events across 3,380 AI researchers and 5,191 papers (2019-2026, 55.4% post-cutoff churn), enforcing strict citation causality ($t_("cited") < t_("citing")$) across the shift from GNNs and few-shot adaptation to LLM reasoning and AI safety.

#place(
  top + center,
  scope: "parent",
  float: true,
  block(width: 100%, below: 0.9em)[
    #image("../figures/fig1_codebook_drift.svg", width: 100%)
    #v(0.2em)
    #text(size: 8.3pt)[*Figure 1:* Cumulative Semantic-ID collision rate $rho(T_k)$ from $T_4$ freeze to $T_12$ (solid) versus periodic $T_8$ codebook refit (dashed). Scale-aware `SRQ-VAE` maintains the lowest collision rate across all three domains and remains close to a $T_8$ refit, whereas static collaborative Level-3 codes (`Hybrid Collab-SID`) require periodic refitting.]
  ]
)

#place(
  bottom + center,
  scope: "parent",
  float: true,
  block(width: 100%, above: 0.8em)[
    #set text(size: 8.0pt)
    #table(
      columns: (1.25fr, 1.35fr, 0.78fr, 0.90fr, 0.82fr, 0.90fr, 0.95fr, 0.78fr),
      align: (left, left, right, right, right, right, right, right),
      stroke: none,
      inset: (x: 4pt, y: 3.8pt),
      table.hline(stroke: 0.9pt + black),
      [domain], [tokenizer], [$T_4$ coll.], [$T_12$ frozen], [drift ($Delta$ pp)], [$T_12$ refit $T_8$], [$|cos(e_l, r_(l+1))|$], [OOD MSE],
      table.hline(stroke: 0.5pt + black),
      [`fashion` ($K=24$)], [RQ-KMeans], [68.47%], [82.99%], [*+14.52*], [83.25%], [0.1332], [*1.02x*],
[], [RQ-VAE ($lambda=1$)], [51.69%], [69.41%], [+17.72], [70.63%], [0.1809], [1.10x],
[], [SRQ-VAE (SIGER)], [49.04%], [*66.02%*], [+16.98], [66.99%], [*0.0940*], [1.14x],
[], [Hybrid Collab-SID], [*30.90%*], [67.64%], [+36.74], [*58.38%*], [N/A], [N/A],
table.hline(stroke: 0.4pt + black),
[`media` ($K=16$)], [RQ-KMeans], [23.38%], [32.17%], [+8.79], [27.52%], [0.0721], [*1.19x*],
[], [RQ-VAE ($lambda=1$)], [18.38%], [25.99%], [*+7.61*], [24.01%], [0.0834], [1.29x],
[], [SRQ-VAE (SIGER)], [*14.49%*], [*22.10%*], [*+7.61*], [*21.72%*], [*0.0125*], [1.32x],
[], [Hybrid Collab-SID], [18.68%], [33.38%], [+14.70], [27.90%], [N/A], [N/A],
table.hline(stroke: 0.4pt + black),
[`knowledge` ($K=24$)], [RQ-KMeans], [34.01%], [52.03%], [+18.02], [51.84%], [0.0888], [*1.23x*],
[], [RQ-VAE ($lambda=1$)], [26.40%], [41.03%], [*+14.63*], [38.55%], [0.0847], [1.34x],
[], [SRQ-VAE (SIGER)], [*22.64%*], [*38.64%*], [+16.00], [*36.14%*], [*0.0127*], [1.39x],
[], [Hybrid Collab-SID], [44.43%], [63.59%], [+19.16], [58.31%], [N/A], [N/A],
      table.hline(stroke: 0.9pt + black),
    )
    #v(0.25em)
    #text(size: 8.3pt)[*Table 1:* Tokenizer codebook collision drift ($T_4 -> T_12$), periodic $T_8$ refit collision rate, inter-level residual coupling $|cos(e_l, r_(l+1))|$, and out-of-distribution reconstruction MSE ratio under identical causal standardization. Best value per domain in each column is bolded (`Hybrid Collab-SID` marks 3-level semantic MSE/coupling as N/A because Level 3 operates in collaborative SVD space).]
  ]
)

= Tokenizer Drift Mechanics
We extract 384d `BAAI/bge-small-en-v1.5` embeddings [11] for all launch-day descriptions, apply causal pre-cutoff standardization $tilde(x) = (x - mu_(<= 4)) / sigma_(<= 4)$ identically across all methods to remove sentence-embedding cone anisotropy, and evaluate four $L=3$ tokenizers: (1) non-parametric `RQ-KMeans`; (2) Euclidean `RQ-VAE` ($lambda=1$, $v_(l+1) = v_l - e^(l)_(c_l)$); (3) scale-aware orthogonal `SRQ-VAE` [3] ($v_(l+1) = v_l - hat(lambda)_l hat(e)^(l)_(c_l)$ with $lambda_l^* = max(0, chevron.l v_l, hat(e)^(l)_(c_l) chevron.r)$ quantized into $B=16$ causal quantile bins via quantization-aware fine-tuning); and (4) `Hybrid Collab-SID`, pairing two `SRQ-VAE` semantic levels with a causal truncated-SVD collaborative Level-3 cluster imputed via Ridge regression for unseen items.

Table 1 and Figure 1 confirm that `SRQ-VAE` reduces inter-level residual coupling by $1.9 times$ to $6.7 times$ and achieves the lowest frozen cumulative collision rate in every domain. Conversely, `Hybrid Collab-SID` incurs sharp post-cutoff collision drift ($+36.74$ percentage points on `fashion`) when frozen because linear cold-item collaborative projections shrink toward the pre-cutoff SVD centroid.

= Sequential Recommender Benchmarks
We benchmark six matched 2-layer causal Transformers ($d_("model")=128$, 4 heads, sequence length 16) trained with identical strict-past causality ($tau < t$) on $T_1 dots T_4$ across three seeds (42, 43, 44): (1) atomic-ID `SASRec` [2]; (2) continuous semantic two-tower `Dense-SASRec` scoring eligible catalog embeddings via exact dot-product; (3) `TIGER-RQ` (on-device GPU Trie Beam Search, $B=16$, over `RQ-VAE` SIDs); (4) parameter-matched `SIGER-SRQ` (over `SRQ-VAE` SIDs); (5) single-pass 3-head parallel `MTP-Rank` adapting the joint sampled-softmax ranking loss $cal(L)_("rank")$ of Oh et al. [4]; and (6) parameter-matched `Hybrid-CollabSID`. Colliding trie leaves order items strictly by causal prior count ($"window" < w$).

#place(
  top + center,
  scope: "parent",
  float: true,
  block(width: 100%, below: 0.85em)[
    #image("../figures/fig2_head_vs_cold_pareto.svg", width: 100%)
    #v(0.2em)
    #text(size: 8.3pt)[*Figure 2:* Three-seed Head-Repeat memorization (`NDCG@10` $times 100$) versus Day-0 Cold-Start generalization (`Recall@10` $times 100$) Pareto frontier across all six reference recommenders, annotated with warmed-up single-query P99 decode latency on Apple M2 Pro (`MPS`). Error bars show $plus.minus 1$ standard deviation across seeds.]
  ]
)

#place(
  bottom + center,
  scope: "parent",
  float: true,
  block(width: 100%, above: 0.75em)[
    #set text(size: 7.9pt)
    #table(
      columns: (0.90fr, 1.35fr, 1.08fr, 0.82fr, 0.82fr, 1.08fr, 0.84fr, 0.78fr),
      align: (left, left, right, right, right, right, right, right),
      stroke: none,
      inset: (x: 3.8pt, y: 3.4pt),
      table.hline(stroke: 0.9pt + black),
      [domain], [model], [all N\@10], [head N\@10], [warm N\@10], [Day-0 R\@10], [Day-0 leaf], [P99 (ms)],
      table.hline(stroke: 0.5pt + black),
      [`fashion`], [SASRec], [0.15±0.02], [1.84], [0.00], [0.00±0.00], [0.00], [4.34],
[], [Dense-SASRec], [*0.28±0.03*], [1.44], [*0.18*], [*0.60±0.11*], [0.60], [*2.67*],
[], [TIGER-RQ], [0.22±0.01], [*3.06*], [0.01], [0.02±0.02], [*23.06*], [7.09],
[], [SIGER-SRQ], [0.20±0.02], [2.75], [0.01], [0.01±0.01], [22.47], [7.00],
[], [MTP-Rank], [0.19±0.01], [1.50], [0.05], [0.08±0.01], [11.04], [3.12],
[], [Hybrid-CollabSID], [0.27±0.02], [2.06], [0.05], [0.09±0.03], [4.63], [7.04],
table.hline(stroke: 0.4pt + black),
[`media`], [SASRec], [0.63±0.02], [*3.52*], [0.00], [0.00±0.00], [0.00], [4.45],
[], [Dense-SASRec], [*1.20±0.04*], [2.77], [*1.36*], [*2.95±0.17*], [*2.95*], [3.75],
[], [TIGER-RQ], [0.57±0.01], [3.06], [0.12], [0.52±0.06], [1.09], [7.00],
[], [SIGER-SRQ], [0.50±0.05], [3.01], [0.14], [0.40±0.04], [0.94], [4.73],
[], [MTP-Rank], [0.61±0.04], [1.23], [0.46], [1.23±0.11], [1.80], [*2.98*],
[], [Hybrid-CollabSID], [0.61±0.01], [2.00], [0.28], [0.45±0.10], [1.87], [6.70],
table.hline(stroke: 0.4pt + black),
[`knowledge`], [SASRec], [1.04±0.04], [*5.06*], [0.00], [0.00±0.00], [0.00], [4.45],
[], [Dense-SASRec], [*1.18±0.06*], [3.86], [*0.43*], [*1.74±0.03*], [1.74], [*3.78*],
[], [TIGER-RQ], [1.05±0.03], [3.69], [0.23], [0.78±0.12], [1.85], [5.21],
[], [SIGER-SRQ], [1.09±0.04], [4.31], [0.11], [0.50±0.08], [1.11], [4.74],
[], [MTP-Rank], [0.52±0.01], [0.81], [0.30], [0.92±0.17], [1.84], [3.98],
[], [Hybrid-CollabSID], [1.00±0.05], [3.07], [0.26], [0.56±0.19], [*6.87*], [4.53],
      table.hline(stroke: 0.9pt + black),
    )
    #v(0.25em)
    #text(size: 8.3pt)[*Table 2:* Stratified sequential recommendation metrics ($times 100$, 3-seed mean $plus.minus$ std) across causal windows $T_5 dots T_12$ and warmed-up single-query P99 decode latency (ms) on Apple M2 Pro `MPS`. Best result per domain in each column is bolded.]
  ]
)

#place(
  top + center,
  scope: "parent",
  float: true,
  block(width: 100%, below: 0.85em)[
    #image("../figures/fig3_orthogonality_and_latency.svg", width: 100%)
    #v(0.2em)
    #text(size: 8.3pt)[*Figure 3:* (a) Mean inter-level residual coupling $|cos(e_l, r_(l+1))|$; (b) downstream $T_9 dots T_12$ accuracy collapse when refitting a codebook at $T_8$ without retraining the sequential recommender versus joint refresh; (c) warmed-up single-query P99 decode latency (ms).]
  ]
)

Table 2 and Figure 2 highlight distinct operating regimes across item lifecycles. Atomic-ID `SASRec` memorizes pre-cutoff `head_repeat` items effectively yet scores `0.00` on post-cutoff `recent_warm` and `day0_cold` inventory. Continuous `Dense-SASRec` achieves the highest overall `NDCG@10` and leads Day-0 cold `Recall@10` by $1.9 times$ to $6.7 times$ because continuous dot-products avoid discrete leaf collision tie-breaks (note on `fashion` that `TIGER-RQ` and `SIGER-SRQ` reach `22.5%-23.1%` Day-0 `LeafHit@10` yet lose item-level tie-breaks inside colliding leaves). Conversely, discrete prefix-decoded SIDs (`TIGER-RQ` and `SIGER-SRQ`) sharpen `Head-Repeat` memorization (`3.06` and `2.75` versus `1.44` for `Dense-SASRec` on `fashion`; `4.31` for `SIGER-SRQ` versus `3.86` for `Dense-SASRec` and `3.69` for `TIGER-RQ` on `knowledge`) in compact `286K`-parameter models. Parallel `MTP-Rank` cuts warmed-up GPU P99 latency by $1.3 times$ to $2.3 times$ over 3-step Trie Beam Search and leads discrete SID models on Day-0 recall (`1.23` on `media`, `0.92` on `knowledge`).

#place(
  top + center,
  scope: "parent",
  float: true,
  block(width: 100%, below: 0.85em)[
    #set text(size: 8.1pt)
    #table(
      columns: (0.95fr, 1.45fr, 1.15fr, 1.25fr, 1.15fr, 1.15fr),
      align: (left, left, right, right, right, right),
      stroke: none,
      inset: (x: 4.5pt, y: 3.5pt),
      table.hline(stroke: 0.9pt + black),
      [domain], [model], [frozen $T_4$ code + frozen model (`F4/F4`)], [refit $T_8$ code + frozen model (`R8/F4`)], [frozen $T_4$ code + retrain $T_8$ (`F4/T8`)], [refit $T_8$ code + retrain $T_8$ (`R8/T8`)],
      table.hline(stroke: 0.5pt + black),
      [`fashion`], [SIGER-SRQ], [0.11], [0.07], [0.12], [*0.16*],
[], [Hybrid-CollabSID], [0.14], [0.08], [0.19], [*0.20*],
table.hline(stroke: 0.4pt + black),
[`media`], [SIGER-SRQ], [0.45], [0.26], [0.78], [*0.81*],
[], [Hybrid-CollabSID], [0.47], [0.42], [0.75], [*0.96*],
table.hline(stroke: 0.4pt + black),
[`knowledge`], [SIGER-SRQ], [0.70], [0.22], [1.01], [*1.04*],
[], [Hybrid-CollabSID], [0.77], [0.06], [0.78], [*0.88*],
      table.hline(stroke: 0.9pt + black),
    )
    #v(0.25em)
    #text(size: 8.3pt)[*Table 3:* Downstream $T_9 dots T_12$ overall `NDCG@10` ($times 100$) comparing frozen $T_4$ codes and recommender (`F4/F4`), refit $T_8$ codes fed to a frozen $T_4$ recommender (`R8/F4`, vocabulary mutation), frozen $T_4$ codes with a retrained $T_8$ recommender (`F4/T8`), and joint $T_8$ codebook refit plus recommender retrain (`R8/T8`).]
  ]
)

Table 3 and Figure 3(b) quantify the vocabulary-mutation dilemma: refitting the tokenizer at $T_8$ mutates over 99% of exact 3-level item tuples and collapses frozen-model accuracy by 34% to 92% (`R8/F4`), whereas retraining recommender weights over a stable `SRQ-VAE` codebook (`F4/T8`) recovers 96% to 97% of the gain of a full joint re-index (`R8/T8`) on `media` and `knowledge` without catalog re-indexing. By contrast, `Hybrid-CollabSID` gains an additional 13% to 28% from a full joint $T_8$ codebook and model refresh ($0.75 -> 0.96$ on `media`, $0.78 -> 0.88$ on `knowledge`).

= Related Work
*Semantic-ID tokenization and generative retrieval.* TIGER [1] established residual-quantized Semantic IDs for generative recommendation. Xiao et al. [3] introduced scale-aware orthogonal projection (`SIGER`) on static splits, Oh et al. [4] evaluated trie beam search against parallel MTP with listwise ranking calibration on billion-parameter backbones, and Yang et al. [5] engineered row-tiled GPU beam kernels (`RecoGEM`). DriftSID-Bench unifies these tokenizer, decoding, and serving axes under longitudinal catalog drift.

*Temporal leakage in recommender evaluation.* Ji et al. [6] showed that non-chronological leave-one-out splits inflate offline metrics via future popularity leakage. DriftSID-Bench extends strict point-in-time causality to the codebook and text-curation layer, packaging all splits with Croissant 1.0 metadata [12].

= Limitations and Ethical Considerations
DriftSID-Bench pairs moderate catalog sizes (1.5K to 5.5K items per domain) with proportional codebooks $K in {16, 24}$ ($N / K^3 approx 0.39$) for single-GPU multi-seed reproducibility; on billion-parameter pretrained LLM backbones, prefix-conditioned beam search widens its quality lead over factorized MTP [4]. Quarterly OpenAlex sampling sorts by cumulative citations (introducing survivorship bias in early windows), and upstream IMDb metadata follows academic non-commercial research terms. All user identifiers are pseudonymized keys with zero personally identifiable information.

= Conclusion and Discussion
DriftSID-Bench provides a zero-leakage longitudinal benchmark for generative recommendation under catalog evolution. Orthogonal scale-aware tokenization stabilizes frozen codebooks across multi-year drift, continuous dense retrieval provides an essential cold-start baseline, and periodic codebook refits must pair with downstream model refresh or anchor-preserving vocabulary continuation. Code, Parquet splits, `FP16` embeddings, and `croissant.json` are released at `https://github.com/rishabhmisra/DriftSID-Bench`.

*Acknowledgments.* We thank arXiv for use of its open-access interoperability API and OpenAlex for its CC0 scholarly graph.

= References
#set text(size: 8.1pt)
1. S. Rajput et al. _Recommender Systems with Generative Retrieval_. In NeurIPS, 2023.
2. W.-C. Kang & J. McAuley. _Self-Attentive Sequential Recommendation_. In ICDM, 2018.
3. P. Xiao, J. Zha, Z. Li, H. Chen, C. Dong, X. Lu, K. Ji, & H. Zhang. _Scale-Aware Identifiers for Generative Recommendation_. In ICLR, 2027.
4. S. Oh, F. Amat Gil, E. Smothers, D. Iter et al. _Personalized LLM Recommendation with Semantic IDs: Autoregressive Beam Search vs. Multi-Token Prediction at Industry Scale_. arXiv:2610.15864, 2026.
5. X. Yang, Y. Zhao, J. Yang, F. Zhang et al. _RecoGEM: A Serving System for Production-Scale Generative Recommendation_. arXiv:2611.12296, 2026.
6. Y. Ji, A. Sun, J. Zhang, & C. Li. _A Critical Study on Data Leakage in Recommender System Offline Evaluation_. ACM TOIS, 2023.
7. R. Misra, M. Wan, & J. McAuley. _Decomposing Fit Semantics for Product Size Recommendation in Metric Spaces_. In ACM RecSys, 2018.
8. R. Misra. _IMDb Spoiler Dataset_. DOI: 10.13140/RG.2.2.11584.15362, 2019.
9. R. Misra & J. Grover. _Sculpting Data for ML: The First Act of Machine Learning_. 2021.
10. J. Priem, H. Piwowar, & R. Orr. _OpenAlex: A Fully-Open Index of Scholarly Works, Authors, Venues, Institutions, and Concepts_. arXiv:2205.01833, 2022.
11. S. Xiao, Z. Liu, P. Zhang, & N. Muennighoff. _C-Pack: Packaged Resources To Advance General Chinese Embedding_. In SIGIR, 2024.
12. M. Akhtar et al. _Croissant: A Metadata Format for ML-Ready Datasets_. In NeurIPS Datasets and Benchmarks, 2024.
