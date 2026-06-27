# P09 — Continual Learning & Monitoring (Section I.8)

> **Project:** P09 — Citation Recommendation System ("NLP in Industry" final assignment)
> **Author:** Le Dinh Minh Quan — student 23127460
> **Package:** `citerec` — Prefetch → Rerank pipeline (SciLit-style), LOCAL + GLOBAL modes
> **Reference designs:** SciLit (Gu et al., ACL 2023 demo, [arXiv:2306.03535](https://arxiv.org/abs/2306.03535)) + Local Citation Recommendation w/ HAtten (Gu et al., ECIR 2022, [arXiv:2112.01206](https://arxiv.org/abs/2112.01206))
> **Module of record:** `src/citerec/monitoring/drift_report.py`

This document specifies how the deployed citation recommender **stays accurate over time**: how fresh data is collected, how the model is periodically retrained, how degradation is detected, what is monitored online and offline, and which model-drift risks are tracked together with their mitigations. It is the operational complement to the training plan (Design Brief §4) and the risk register (Design Brief §8).

---

## 1. Why continual learning is non-optional here

The trainable core of P09 is a **context → cited-paper bi-encoder** fine-tuned on **real citation edges** (`allenai/scirepeval` config `cite_prediction` for GLOBAL/paper→paper supervision, `saier/unarXive_citrec` for LOCAL context→cited supervision), optionally followed by a `(context, candidate)` cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L6-v2`, Apache-2.0). The candidate pool / search corpus is `gfissore/arxiv-abstracts-2021` (**CC0-1.0**, ~2.0M papers).

Two structural facts make this a system that **decays without intervention**:

1. **The corpus is a frozen 2021 snapshot.** `gfissore/arxiv-abstracts-2021` ends in 2021 and is arXiv-only. Every month that passes, a larger fraction of the citations a real author would want to make point at papers the system has never seen. This is *unavoidable* recency decay — a property of the data, not the model.
2. **The supervision signal is itself a moving target.** Citation behaviour, terminology, and topic distribution in science shift continuously (e.g. the explosion of "LLM", "diffusion", "retrieval-augmented" contexts after the 2021 cut). A bi-encoder fine-tuned on pre-2021 edges progressively mismatches post-cutoff query language even on papers that *are* in the corpus.

Continual learning addresses (2) directly (retrain on fresher edges) and partially mitigates (1) (re-embed an expanded corpus). Monitoring exists to **measure** both before users do.

---

## 2. New-data collection

We collect three complementary streams. Two are explicit content; one is implicit behavioural feedback. All collection is **append-only and privacy-aware** — by Design Brief §8 risk #6, raw LOCAL manuscript context is **never** logged when the brain is off, and is never persisted in cleartext.

### 2.1 Stream A — new papers (corpus growth)

| Source | What it adds | License posture |
|---|---|---|
| arXiv post-2021 (OAI-PMH / `arxiv-abstracts` refresh) | new candidate papers + new citing→cited edges | permissive metadata; keeps the CC0 corpus path clean |
| `allenai/scirepeval` `cite_prediction_aug2023refresh` (train 475.7K) | refreshed citation triplets past the original snapshot | ODC-BY → **research-only for redistribution** |
| `allenai/scirepeval` `cite_prediction_new` (train 6.2M, graded) | scale + graded hard-negative grade `neg.score ∈ {-1,0,1}` | ODC-BY → research-only |

New papers flow into `data/corpus.py` (normalized to `Paper{id,title,abstract,authors,fields,year,cited_ids}`) and become both new **candidates** (re-embedded into the index) and, where citation edges exist, new **training positives** mined by `data/citation_pairs.py`.

> **License hygiene (Design Brief §8 risk #10):** the *shippable* model and index stay on the permissive path (corpus CC0, encoders `BAAI/bge-small-en-v1.5` MIT / `malteos/scincl` MIT / `allenai/specter2_base` Apache-2.0, reranker `ms-marco-MiniLM-L6-v2` Apache-2.0). ODC-BY scirepeval edges and CC-BY-SA `unarXive_citrec` are used as **training supervision under research terms** and are flagged research-only; they are not redistributed inside a commercial artifact.

### 2.2 Stream B — accepted / rejected recommendation feedback (implicit labels)

Every served recommendation is an opportunity to learn. The `/recommend` response already carries a stable `paper_id`, the stage scores (`prefetch_score`, final `score`, `reranked` flag) and the `decisions{}` trace; the UI/CLI records the user's action against it. This produces **implicit relevance labels** at near-zero annotation cost:

| User action | Implicit label | Use in retraining |
|---|---|---|
| Inserts / keeps a recommended citation (top-1 or top-K click-through) | **positive** (context → that paper is a true edge) | strong positive for `(anchor, positive)` pairs |
| Skips the top candidate but accepts a lower-ranked one | **graded positive** + **soft negative** on the skipped-over items | reranker fine-tuning (ordering signal) |
| Rejects/dismisses the whole list (no citation taken) | **weak negative** on the surfaced set (or an abstain that *should* have fired) | hard-negative pool + abstain-gate calibration |
| Accepts after the system **abstained** (found one manually) | **false abstain** (recall miss) | lowers `τ_abstain`; flags coverage gaps |

These are **weak / biased** labels (position bias, presentation bias, popularity bias — see §6 risk #3) and are therefore used as **lower-weight, deduplicated, false-negative-scrubbed** signal, never as sole ground truth. They are logged as `(query_hash, mode, candidate_id, rank, stage_scores, action, index_version, model_version, ts)` — note **`query_hash`, not raw context**, to honour the privacy constraint. Accepted-citation pairs that survive scrubbing become genuine `context → cited` positives — exactly the signal the offline benchmarks (`unarXive_citrec`, `BeIR/scidocs`) approximate.

### 2.3 Stream C — explicit corrections (optional)

When a reviewer/editor flags "this obvious citation is missing" (the GLOBAL completeness-check job-to-be-done), that is a **high-quality hard positive** with a known missed paper id. These rare, high-signal corrections are weighted above implicit feedback.

---

## 3. Retraining & fine-tuning loop

Retraining reuses the **exact** training machinery of Design Brief §4 — `MultipleNegativesRankingLoss` (or `CachedMultipleNegativesRankingLoss` on T4/L4), `BatchSamplers.NO_DUPLICATES`, IR-metric model selection, paper-level (not edge-level) train/val splits. The continual loop layers a periodic refresh on top.

### 3.1 The iterative re-mining loop (HAtten train → re-embed → re-prefetch)

This is the single most important quality lever and is run on every retrain cycle (Design Brief §4.1, "Round 1+ iterative refresh"):

```
                 ┌──────────────────────────────────────────────────────────┐
                 │  PERIODIC CITERREC RETRAIN CYCLE (data/citation_pairs.py) │
                 └──────────────────────────────────────────────────────────┘

  (1) RE-MINE EDGES        new arXiv papers + scirepeval refresh + accepted-feedback positives
        │                  → fresh (anchor, positive) pairs; split by citing-paper (no leakage)
        ▼
  (2) ROUND-0 NEGATIVES    scirepeval pre-mined `neg` + BM25 top-K over corpus minus gold
        │
        ▼
  (3) TRAIN epoch 1        SentenceTransformerTrainer, MNRL scale=20, NO_DUPLICATES sampler
        │                  base = bge-small (384-d, default/T4) or scincl/specter2_base (768-d)
        ▼
  (4) RE-EMBED corpus      with the current checkpoint  ← the expensive pass
        │
        ▼
  (5) RE-PREFETCH top-K    K≈50–100 per anchor; REMOVE gold AND any other true citation
        │                  of the anchor  (FALSE-NEGATIVE SCRUB — co-citations are the trap)
        ▼
  (6) REFRESH HARD-NEGS    sample the scrubbed remainder → harder, realistic negatives
        │
        └──────────► back to (3) for epoch 2  (bi-encoder 1–2 epochs; reranker 1)
                                 │
                                 ▼
                     (7) TRAIN RERANKER (optional second stage, training/train_reranker.py)
                         pairs (context, candidate) from prefetcher top-2000; BCE; 1 epoch
                                 │
                                 ▼
                     (8) OFFLINE GATE (§4) → BLUE/GREEN RE-EMBED + index_version bump (§5)
```

The false-negative scrub at step (5) is mandatory: a co-cited paper that *is* a legitimate citation of the anchor must not be sampled as a negative, or the model is punished for being right. This is the classic citation-mining trap called out in Design Brief §4.3.

### 3.2 Retraining cadence

| Trigger | Cadence | What runs |
|---|---|---|
| **Scheduled** corpus + edge refresh | quarterly (or when ≥N new edges accumulate) | full §3.1 loop; new bi-encoder checkpoint + reranker |
| **Feedback-accumulation** | when accepted/rejected implicit labels exceed a volume floor | incremental fine-tune warm-started from current checkpoint, feedback as lower-weight positives |
| **Drift-triggered** (from §4/§5) | on-demand | emergency retrain when offline Recall@K/MRR or online acceptance-rate breaches a threshold |
| **New-paper-only** (no model change) | as papers arrive | re-embed + index append under a new `index_version`; **no retrain** when query language is stable |

Note the last row: adding candidates is cheaper than retraining. When monitoring shows the *encoder* is still healthy but *coverage* is the problem, we re-embed and append new papers without touching weights.

### 3.3 Blue/green re-embed + `index_version` bump

Retraining a bi-encoder changes the embedding geometry, so **scores are only comparable within a single `index_version`** (Design Brief §6). Promotion is therefore atomic and gated:

1. Build the new index under a **new `index_version`** (e.g. `arxiv2021.v3-bge-small` → `arxiv2024.v4-bge-small`).
2. **Validate** on the held-out eval sets (§4) — the new index must not regress headline Recall@K/MRR.
3. `GET /healthz` enforces **embedding dim == index dim** and refuses to serve on mismatch (you cannot mix 384-d bge-small and 768-d scincl/specter2 vectors in one index).
4. **Atomic flip** blue→green; `GET /version` exposes the new `index_version`, `model_version{}`, git SHA and corpus snapshot date.
5. On regression, the flip is aborted and the previous `index_version` keeps serving — instant rollback.

The `models/model_registry.py` module owns `index_version` / `model_version{}` provenance; `monitoring/drift_report.py` reads it so every metric is attributable to the exact model+index that produced it.

---

## 4. Detecting performance degradation

Degradation is detected on **two independent planes** — offline (ground-truth, slow, trustworthy) and online (behavioural, fast, biased). Neither alone is sufficient; agreement between them is the strongest signal.

### 4.1 Offline — rolling held-out evaluation

A **rolling held-out set** of citation edges is maintained: recent edges are held out of training and used purely for evaluation, refreshed each cycle so the eval window tracks "current" science. Split is by **time or paper**, never by edge (no test edge appears in any training pair). The candidate pool is the full corpus minus the citing paper and its versions; out-of-snapshot gold targets are dropped and **counted as coverage loss** (this is itself a recency signal).

| Mode | Held-out source | Headline metrics | Relevant set |
|---|---|---|---|
| LOCAL | `saier/unarXive_citrec` test (225.1K paragraphs); ACL-200/RefSeer/arXiv as research-use cross-checks | **Recall@K = Hits@K**, **MRR** (usually single-gold) | the specific cited paper |
| GLOBAL | `BeIR/scidocs` + `BeIR/scidocs-qrels`; `mteb/scidocs-reranking`; `scidocs_view_cite_read` | **Recall@K**, **MAP@K**, **nDCG@K**, **MRR** | all of R(P) in corpus (multi-relevant) |

Computed by `training/metrics.py` (`evaluate_ir`: Recall@K / MRR / nDCG@K + MAP@K), with K ∈ {5,10,20,50,100,200,500,1000,2000}. We separate **prefetch-stage Recall@{large K}** from **end-to-end post-rerank Recall@{small K}** so a regression can be localized to the retriever vs the reranker.

**Degradation alert** fires when, on the rolling set, headline metrics drop more than a tolerance below the promoted baseline — e.g. **Recall@10 down > ~3 absolute points** or **MRR down > ~0.02** versus the `index_version` baseline, sustained across two consecutive eval windows (one window guards against noise). Sanity anchors from HAtten/SciLit (different corpus, orientation only): ACL-200 MRR 0.531 / R@10 0.779; RefSeer 0.380 / 0.623; arXiv 0.278 / 0.475.

### 4.2 Online — behavioural drift (no labels needed)

Offline metrics lag (they need ground-truth edges, which accrue slowly). Online behavioural signals catch problems within hours:

- **Acceptance-rate drift.** The business proxy from Design Brief §1 (top-1 / top-5 click-through, % of recommendations kept/inserted). A sustained drop in acceptance rate, controlled for traffic mix, is the earliest real-world degradation signal.
- **Abstain-rate drift.** The `DecideAbstain` gate (D5; `τ_abstain` = 0.35 LOCAL / 0.25 GLOBAL, hard floor `τ_hard=0.15`) abstains when no candidate clears threshold. A **rising abstain rate** means queries increasingly find no confident citation — the classic fingerprint of corpus recency loss and topic drift (the right answers are post-2021 papers not in the index). A **falling abstain rate with falling acceptance** means the opposite failure: overconfident wrong answers.
- **Coverage-gate widen rate.** The `CoverageGate` (D4; fires on `rrf_top1 < 0.40 OR pool_size < 30 OR overlap_frac < 0.15`, loop ≤ `max_widen=2`) widening more often signals that prefetch quality is sliding for current queries.

A divergence between offline (still healthy) and online (degrading) is itself diagnostic: it typically means **input/topic drift past the corpus snapshot** rather than a model-quality regression — the model is fine, the world moved.

---

## 5. Monitoring metrics

`monitoring/drift_report.py` emits a periodic drift report from the request logs + the rolling offline eval, attributed to `index_version` / `model_version{}`. Proposed metrics:

### 5.1 Operational / volume

| Metric | Definition | Why it matters |
|---|---|---|
| **Request volume** | requests/min, /hr, /day | load + denominator for every rate below; baseline for anomaly detection |
| **Mode split** | fraction LOCAL vs GLOBAL vs MIXED (from D1 `DETECT_MODE`) | a sudden shift changes which thresholds dominate and which corpus gaps bite |
| **Abstain rate** | fraction of responses with `abstained:true` (D5), split by mode | headline drift signal (§4.2); rising ⇒ recency/topic gap; falling-with-low-acceptance ⇒ overconfidence |
| **Coverage-widen rate** | fraction of requests where D4 fired (and how many widen loops) | prefetch-quality health for current query language |

### 5.2 Quality / behavioural

| Metric | Definition | Why it matters |
|---|---|---|
| **Acceptance rate** | top-1 / top-5 click-through; % recommendations kept | primary online quality proxy; drives drift-triggered retrain |
| **Self-recommendation rate** | fraction where a self-cite was caught by `KnownCiteFilter` (D2) | self-cite gaming guard (§6 risk #2) |
| **Rerank-fire rate** | fraction where D4 ran the cross-encoder (ambiguous: `margin < 0.05 OR pool_size > 100`) | tracks ambiguity of incoming queries + CE cost driver |
| **Head-vs-tail recall** | Recall on highly-cited vs long-tail papers (offline) | popularity-bias / Matthew-effect monitor (§6 risk #3) |

### 5.3 Latency (SLO)

| Metric | Target (from Design Brief §1, §6) | Notes |
|---|---|---|
| **Latency p50 `total_ms`** | low tens of ms typical | prefetch (FAISS) is single-digit ms |
| **Latency p95 `total_ms`** | bounded; CE is the dominant cost | gated rerank ~70 ms / 200 pairs (GPU); cap `prefetch_k`, offer `rerank:false` fast tier |
| **Per-stage timings** | `embed / faiss / bm25 / rrf / rerank / brain / total` | already in the `/recommend` `timings_ms{}`; localizes a latency regression |

### 5.4 Reliability / fallback

| Metric | Definition | Why it matters |
|---|---|---|
| **Brain-fallback rate** | fraction where the optional `claude-opus-4-8` brain was requested but unavailable (no `ANTHROPIC_API_KEY`, API error, timeout) → rule-only path | brain is opt-in / OFF by default; a spike means degraded reasoning quality or a config/key problem. `decisions.brain_used` makes this directly countable |
| **Degraded-mode rate** | fraction served on the numpy/pandas/sklearn fallback (TF-IDF dense, BM25-lite, cosine rerank) instead of bge/FAISS/CE | heavy deps lazy-imported; degraded path = lower quality. `/healthz.degraded_mode` surfaces it |
| **Healthz failures** | dim-mismatch refusals, index-not-loaded, FAISS-unreachable | a dim mismatch after a bad re-embed is the prime release hazard the gate exists for |

### 5.5 Drift (input + embedding)

| Metric | Definition | Why it matters |
|---|---|---|
| **Input drift** | distribution shift of incoming query text vs the training/baseline distribution — token/vocabulary novelty rate (share of OOV / post-cutoff terms like emerging method names), category mix, query length | catches topic drift *before* metrics drop; rising novelty ⇒ language the encoder never trained on |
| **Embedding drift** | distribution shift of query/candidate **embedding** vectors vs a stored baseline reference (e.g. PSI / population-stability or cosine-to-centroid summaries over the embedding space) | the model-internal counterpart of input drift; the encoder "sees" queries land in unfamiliar regions of vector space |
| **Out-of-snapshot hit rate** | fraction of accepted citations (when known) or eval gold that point outside the 2021 snapshot | direct, quantified recency-decay meter |

> All §5 metrics are bucketed by `index_version` and `model_version{}` so a drift report never compares apples to oranges across a blue/green flip, and a post-flip regression is immediately attributable to the new artifact.

---

## 6. Model-drift risks & mitigation

These extend the Design Brief §8 risk register with the **temporal / feedback-loop** failure modes specific to a continually-learning recommender.

| # | Drift risk | Mechanism | Detection (this doc) | Mitigation |
|---|---|---|---|---|
| 1 | **Corpus recency** (past the 2021 snapshot) | `gfissore/arxiv-abstracts-2021` ends 2021, arXiv-only; the right citation increasingly lives outside the index | rising **abstain rate** + rising **out-of-snapshot hit rate** + offline coverage loss (§4.1, §4.2) | Stream-A new-paper ingestion + **blue/green re-embed** with `index_version` bump (§3.3); UI banner "corpus = arXiv through 2021"; never claim exhaustiveness |
| 2 | **Topic / concept drift** | new methods & terminology after cutoff ("LLM", "RAG", "diffusion") mismatch a pre-2021 encoder even for in-corpus papers | **input drift** (OOV/novel-term rate) + **embedding drift** + acceptance/offline divergence (§4.2, §5.5) | scheduled + drift-triggered retrain on refreshed edges (`cite_prediction_aug2023refresh` / `cite_prediction_new`); iterative hard-negative refresh (§3.1) |
| 3 | **Popularity / feedback loop** (Matthew effect) | implicit accept/reject labels are biased toward what was *shown*; dense+BM25 over-rank highly-cited papers → train on those accepts → over-rank them more → niche/new work buried | **head-vs-tail recall** gap widening; long-tail coverage shrinking; self-recommendation rate (§5.2) | down-weight implicit positives by **log citation count** (popularity debiasing); report head/tail Recall separately; **false-negative scrub** + dedup before any feedback enters training; cap same-author fraction; do not train *only* on accepted top-1 (presentation/position bias) |
| 4 | **Feedback label noise / gaming** | implicit labels are weak; citation cartels can tune wording to surface a clique repeatedly (Design Brief §8 #7) | query-pattern monitoring; self-rec rate; anomaly in acceptance for specific ids | weight implicit < explicit < ground-truth edges; rate-limit; don't expose raw internal scores; treat outputs as suggestions, diversity constraints |
| 5 | **Train/serve geometry skew** | a retrained encoder changes embedding space; serving an old index with a new model (or mixed dims) silently corrupts ranking | `/healthz` **dim guard**; healthz-failure metric (§5.4); offline gate before flip | atomic blue/green; scores compared only within one `index_version`; rollback on regression (§3.3) |
| 6 | **Distillation of bias from research-only edges** | ODC-BY scirepeval / CC-BY-SA unarXive supervision can carry domain skew (CS/STEM/English-heavy) into the shipped permissive model | per-category Recall; domain/language bias monitor (Design Brief §8 #9) | report scope limits; hold out whole categories for cross-domain validation; keep research-only data as supervision only, flagged, never redistributed in the artifact |

The popularity feedback loop (risk #3) is the defining hazard of *this* continual system: it is the one risk that is **created by** the act of learning from feedback, and it is self-reinforcing. It is mitigated structurally (debias + scrub + dedup before training) and watched continuously (head-vs-tail recall in `drift_report.py`), not assumed away.

---

## 7. End-to-end continual-learning + monitoring loop

```
  SERVE  /recommend  ──►  log {query_hash, mode, candidate_id, rank, stage_scores,
   (citerec FSM)            action, decisions, timings_ms, index_version, model_version}
       │                                   │
       │                                   ▼
       │                   monitoring/drift_report.py
       │         ┌─────────────────────────────────────────────┐
       │         │ ONLINE: volume, mode split, abstain rate,    │
       │         │ acceptance, latency p50/p95, brain-fallback, │
       │         │ degraded-mode, input/embedding drift         │
       │         │ OFFLINE: rolling Recall@K / MRR / MAP / nDCG  │
       │         └───────────────────┬─────────────────────────┘
       │                             │  threshold breach?
       │                             ▼
       │            collect new data (Streams A/B/C)
       │                             │
       │                             ▼
       │          data/citation_pairs.py  re-mine edges + accepted-feedback positives
       │                             │   (iterative hard-neg refresh, false-neg scrub)
       │                             ▼
       │          training/train_retriever.py  (+ train_reranker.py)  — MNRL, IR-metric select
       │                             │
       │                             ▼
       │          OFFLINE GATE on rolling held-out set  ──reject──► rollback, keep current
       │                             │ pass
       │                             ▼
       └──────────  BLUE/GREEN re-embed + index_version bump + atomic flip  ◄── /healthz dim guard
```

This closes the loop: serving produces feedback and telemetry; `monitoring/drift_report.py` turns telemetry into drift signals; signals trigger data collection and retraining; the blue/green gate guarantees a retrain can only ever *replace* a healthy model with a measurably-not-worse one, with instant rollback. The system therefore degrades **gracefully and visibly** (rising abstain rate, banner, drift report) rather than silently, and recovers on a bounded, auditable cadence.
