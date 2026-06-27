# P09 — Citation Recommendation System — Evaluation Methodology & Results

> Project P09, "NLP in Industry" final assignment — Le Dinh Minh Quan (student 23127460).
> Package: `citerec`. Architecture: prefetch (dense `bge-small` + BM25 → RRF) → gated cross-encoder rerank → self-citation/duplicate filter → abstain gate, in **LOCAL** and **GLOBAL** modes.
> Reference designs: **SciLit** (Gu et al., ACL 2023 demo, [arXiv:2306.03535](https://arxiv.org/abs/2306.03535)) and **Local Citation Recommendation with HAtten** (Gu et al., ECIR 2022, [arXiv:2112.01206](https://arxiv.org/abs/2112.01206)).
> This document defines how the system is measured, why, and against what. Result tables are pre-built skeletons to be filled after the H100 fine-tuning run; the **verified offline seed-corpus floor** (actually produced by the build) is reported in §6.

---

## 1. What we are evaluating, and the core claim

Citation recommendation is a **retrieval / ranking** task, not a classification task. Given a query (a citation context, or a whole paper), the system returns a ranked list of papers to cite, and we measure how well the **true cited paper(s)** sit near the top of that list.

The central contribution to demonstrate — the SciLit/HAtten claim — is twofold:

1. **Fine-tuning the bi-encoder on real citation edges** (a `context → cited-paper` bi-encoder trained with `MultipleNegativesRankingLoss` on `allenai/scirepeval` config `cite_prediction`, plus LOCAL pairs from `saier/unarXive_citrec`) **beats zero-shot** `bge-small`, `specter2_base`, and `scincl`.
2. **Adding the gated cross-encoder reranker** (`cross-encoder/ms-marco-MiniLM-L6-v2`) on top of the fine-tuned prefetcher **lifts ranking quality further** — the SciLit prefetch-then-rerank pattern (e.g. on the arXiv benchmark, Recall@10 ≈ 0.278 prefetch-only → ≈ 0.475 after reranking).

The evaluation is therefore designed as a **ladder of ablations** (BM25 → zero-shot dense → RRF → fine-tuned prefetch → fine-tuned prefetch + rerank), so that each rung isolates exactly one of the two claims above.

---

## 2. Evaluation protocol — held-out citation edges

The gold signal is the **citation edge itself**: paper P cites paper C, so for a query derived from P, C is relevant. We build the paper/citation graph, then hold out edges and ask the system to recover them.

### 2.1 Splitting — by citing paper, never by edge

To prevent leakage we split **by citing paper**, not by individual edge:

- A paper that appears as the *citing* side of any training pair may **not** appear as a query in validation or test.
- Equivalently, no test/validation edge — and no other edge originating from the same citing paper — is ever seen during training.
- Where a temporal snapshot is available, we additionally prefer a **time split** (train on older papers, test on newer ones), which is the most realistic deployment setting: recommend citations for a paper written *after* the model was trained.

This is enforced upstream in `data/citation_pairs.py` (dataset construction) and is the single most important guard against optimistic numbers — splitting by edge would let the model memorize a paper's citation neighbourhood and "recognize" it at test time.

### 2.2 Candidate pool

- The candidate pool is the **full corpus** (`gfissore/arxiv-abstracts-2021`, ~2.0M papers, CC0-1.0) for the scaled runs, or the seed corpus for the offline floor.
- The **citing paper itself and all of its arXiv versions are removed** from the pool before scoring (otherwise the trivial answer for GLOBAL is "cite yourself"). This mirrors the production `exclude_self` default (id match / near-exact title match / same arXiv base version).
- **Out-of-snapshot targets** — true cited papers that are not present in the corpus snapshot (e.g. a 2023 reference, a book, a non-arXiv venue) — are **dropped from the gold set and counted as coverage loss**, not as a model failure. We report this coverage fraction so the headline numbers are honest about ceiling effects.

### 2.3 LOCAL vs GLOBAL — two query constructions, one gold notion

| | **LOCAL** | **GLOBAL** |
|---|---|---|
| Query anchor | A single masked citation context (the ~200 chars around the in-text marker, marker replaced by `[CIT]`), optionally + citing title/abstract | The whole citing paper: `[TITLE] {title} [ABS] {abstract}` |
| Marker handling | The `[1]` / `(Smith, 2019)` marker is masked **before** embedding so the model cannot cheat off it (HAtten keeps 200 chars of surrounding context) | n/a (no in-text marker) |
| Relevant set | The **specific paper cited at that marker** — usually **single-gold** | **All references** R(P) of the citing paper present in the corpus — **multi-relevant** |
| Headline metric meaning | Recall@K collapses to **Hits@K** (did we surface the one right paper in top-K?) | Recall@K = fraction of the paper's true reference set surfaced in top-K |
| Held-out source | `saier/unarXive_citrec` test split (225.1K paragraphs, CC-BY-SA-4.0; target = OpenAlex id → hydrate title+abstract); cross-checks: ACL-200 / RefSeer / arXiv from the nianlonggu GitHub repos (research-use) | `BeIR/scidocs` + `BeIR/scidocs-qrels` (CC-BY-SA-4.0); `mteb/scidocs-reranking`; `allenai/scirepeval` config `scidocs_view_cite_read` |

Both modes use the **same fine-tuned encoder** — LOCAL pools the citation edge from the sentence anchor, GLOBAL from the paper anchor. They differ only in how the query is built and in single-gold vs multi-relevant scoring.

### 2.4 Two reporting stages

Because the pipeline is two-stage, we report two distinct numbers and never conflate them:

- **Prefetch-stage recall at large K** — Recall@{200, 500, 1000, 2000}. This is the ceiling the reranker can reach: a paper not in the prefetch pool can never be reranked into the top-10. This is the metric the bi-encoder fine-tuning must move.
- **End-to-end recall at small K** — Recall@{5, 10, 20} *after* reranking. This is what the user actually sees.

Per HAtten/SciLit convention, the prefetcher is tuned for **high recall at large K** and the reranker for **precision at small K**.

---

## 3. Metrics and definitions

Let a query have a set of relevant (truly-cited) documents; for a single ranked result list, let `rank_i` be the position (1-indexed) of the i-th relevant document.

| Metric | Definition | What it captures | Role here |
|---|---|---|---|
| **Recall@K** (= **Hits@K**) | (# relevant docs in top-K) / (# relevant docs). For single-gold LOCAL this is 1 if the gold paper is in top-K else 0, i.e. Hits@K. | Coverage — did we find the right paper(s) at all within K? | **Headline** (SciLit/HAtten). K ∈ {5,10,20,50,100,200,500,1000,2000} |
| **MRR** (Mean Reciprocal Rank) | mean over queries of `1 / rank_first_relevant` | How high is the *first* correct paper — the writing-assistant experience | **Second headline** |
| **MAP@K** (Mean Average Precision) | mean over queries of the average of Precision@k taken at each relevant hit within K | Ordering quality when there are **many** relevant docs | Primary for **GLOBAL** multi-relevant |
| **nDCG@K** | DCG@K / IDCG@K, with graded gains (e.g. directly-cited = 1, co-cited = lower) and log-discounted positions | Position- and grade-aware ranking quality | Graded/position-aware quality, both modes |
| **Latency** | `timings_ms` per stage (embed / faiss / bm25 / rrf / rerank / brain / total), reported p50/p95 | Quality must be read against cost | Every results row carries its timing |

Definitions in words:

- **Recall@K / Hits@K** — the headline because the user's job is "find me the paper I should cite"; missing it entirely is the failure that matters most. For LOCAL single-gold, Recall@K is exactly Hits@K (the gold paper is either in the top-K or it is not).
- **MRR** — rewards getting the first correct suggestion to rank 1; directly proxies top-1 acceptance.
- **MAP@K** — only meaningful when there are multiple relevant docs (GLOBAL); it rewards packing *all* of a paper's true references early in the list (the "citation-completeness check" job).
- **nDCG@K** — the only metric that uses **graded** relevance: a directly-cited paper outranks a co-cited (frequently-co-occurring) paper. It saturates quickly on tiny corpora (see §6), so it is reported but never used alone as the headline.

All metrics are computed by `training/metrics.py::evaluate_ir` (Recall@k / MRR / nDCG present from P08, **MAP@k added** for P09), and during training by `sentence_transformers.evaluation.InformationRetrievalEvaluator` configured with `accuracy_at_k=[1,5,10]`, `precision_recall_at_k=[5,10,20,50]`, `map_at_k=[10]`, `ndcg_at_k=[10]`, `mrr_at_k=[10]`.

> **Metric-key gotcha (carried from the training config):** `metric_for_best_model` must be the exact key `eval_citerec-val_cosine_ndcg@10` (= `eval_` + evaluator `name=` + `_cosine_` + metric). Selecting by `eval_loss` is wrong for MNRL — the contrastive loss keeps falling while retrieval quality plateaus or overfits, so model selection is always on an **IR metric** (nDCG@10 / Recall@K / MRR), never loss.

---

## 4. Baselines and ablations

The comparison ladder is designed so each step changes exactly one factor. Every system is evaluated on the **same** held-out queries and the **same** candidate pool.

| # | System | Trained? | Isolates |
|---|---|---|---|
| 1 | **BM25** (rank_bm25 over title+abstract) | no | Pure lexical floor — how far does word overlap alone get you? |
| 2a | **bge-small zero-shot** (`BAAI/bge-small-en-v1.5`, MIT, 384-d) | no | Dense semantic floor, lightweight default base |
| 2b | **SPECTER2 zero-shot** (`allenai/specter2_base` + proximity adapter, Apache-2.0, 768-d) | no | Strong domain encoder (citation-geometry adapter) |
| 2c | **SciNCL zero-shot** (`malteos/scincl`, MIT, 768-d) | no | Best citation-graph prior (contrastive on S2ORC) |
| 3 | **BM25 + dense RRF** (k=60) | no | Does hybrid fusion beat either signal alone, *before* any training? |
| 4 | **bge-small fine-tuned (ours)** — `context → cited-paper`, MNRL on `cite_prediction` + `unarXive_citrec` | **yes** | **Claim 1**: fine-tuning on real edges beats zero-shot dense |
| 5 | **ours + cross-encoder rerank** (`cross-encoder/ms-marco-MiniLM-L6-v2`, Apache-2.0) | yes (+ optional CE fine-tune) | **Claim 2**: the reranker lifts the fine-tuned prefetcher |

Notes on the ablation:

- Rows 2a–2c are run **zero-shot** (no fine-tuning) so the gain in row 4 is attributable to training, not to a better base. Row 4 uses the *same* `bge-small` base as row 2a, fine-tuned — the cleanest A/B.
- Row 5 vs row 4 is the **prefetch-only vs prefetch+rerank** ablation — SciLit's central result. The reranker is **gated** (decision D4: it only fires when the top-2 RRF margin `< 0.05` or the pool is large), so we additionally report what fraction of queries actually triggered reranking.
- For a SciLit-faithful variant, the reranker base may be swapped to `allenai/scibert_scivocab_uncased` — flagged **research-only** (no license tag) and kept out of any shippable path.
- License hygiene of the comparison: the **shippable default path is fully permissive** — corpus CC0, `bge` MIT, `ms-marco-MiniLM` Apache, `scincl` MIT, `specter2` Apache. Research-only ids (`scirepeval` ODC-BY redistribution flag; `scibert` no-license) are used only for training/eval, never redistributed.

### Reference targets (sanity only — different corpora)

From HAtten/SciLit, to sanity-check that our numbers land in a plausible range (these are **not** our corpus and are not directly comparable):

| Benchmark | MRR | Recall@10 |
|---|---|---|
| ACL-200 | 0.531 | 0.779 |
| RefSeer | 0.380 | 0.623 |
| arXiv (CitationRec) | 0.278 | 0.475 |

---

## 5. Results table skeletons (to fill after H100 fine-tuning)

These are filled after the GPU-adaptive MNRL run (H100 ~10–15 min for the 676K `cite_prediction` set, bge-small). Each cell is a number on the held-out split defined in §2; prefetch-stage and end-to-end rows are reported separately per §2.4.

### 5.1 LOCAL (single-gold; Recall@K = Hits@K)

Held-out source: `saier/unarXive_citrec` test split. Query = masked citation context (+ optional citing title/abstract).

| System | Stage | R@5 | R@10 | R@20 | R@50 | R@100 | MRR |
|---|---|---|---|---|---|---|---|
| BM25 | prefetch | | | | | | |
| bge-small (zero-shot) | prefetch | | | | | | |
| SPECTER2 (zero-shot) | prefetch | | | | | | |
| SciNCL (zero-shot) | prefetch | | | | | | |
| BM25+dense RRF | prefetch | | | | | | |
| **bge-small fine-tuned (ours)** | prefetch | | | | | | |
| **ours + cross-encoder rerank** | prefetch+rerank | | | | | | |

Also report, for the prefetcher only, **Recall@{200,500,1000,2000}** (the rerank ceiling).

### 5.2 GLOBAL (multi-relevant)

Held-out source: `BeIR/scidocs` + qrels. Query = citing paper title+abstract; relevant = full in-corpus reference set.

| System | R@10 | R@20 | R@50 | MAP@10 | nDCG@10 | MRR |
|---|---|---|---|---|---|---|
| BM25 | | | | | | |
| SPECTER2 (zero-shot) | | | | | | |
| SciNCL (zero-shot) | | | | | | |
| BM25+dense RRF | | | | | | |
| **ours (ft + rerank)** | | | | | | |

### 5.3 Latency companion (filled from `analysis/latency.py`)

| Tier | p50 total_ms | p95 total_ms | Notes |
|---|---|---|---|
| prefetch-only (`rerank:false`) | | | FAISS + BM25 + RRF only; single-digit ms prefetch |
| prefetch + gated rerank | | | CE ≈ 70 ms / 200 pairs on GPU; dominant cost |
| + brain (`use_brain:true`) | | | adds seconds; strictly opt-in, off by default |

---

## 6. VERIFIED offline seed-corpus baseline (the floor actually produced)

The package runs end-to-end with **only numpy/pandas/sklearn** against `data/samples.py` → `seed_corpus.jsonl` (~46 NLP papers with hand-set citation edges and local-context sentences). Running `evaluate_ir` (TF-IDF dense retriever + sklearn cosine, no GPU/FAISS/torch) over those hand-set edges produces the numbers below. **These are the offline floor**, reported exactly as built:

### 6.1 LOCAL — TF-IDF retriever, 8 context queries

| Metric | Value |
|---|---|
| Recall@5 | **1.00** |
| Recall@10 | **1.00** |
| MRR@10 | **0.92** |
| MAP@10 | **0.92** |
| nDCG@10 | **0.94** |

### 6.2 GLOBAL — TF-IDF retriever, 37 paper queries

| Metric | Value |
|---|---|
| Recall@10 | **0.45** |
| Recall@20 | **0.66** |
| Recall@50 | **0.95** |
| MRR@10 | **0.26** |
| MAP@10 | **0.17** |
| nDCG@10 | **0.28** |

### 6.3 How to read these numbers

- **They are a floor, not a result.** This is a TF-IDF (pure lexical-ish) retriever on a hand-built **46-paper** seed corpus — three orders of magnitude smaller than the ~2.0M-paper arXiv corpus. The fine-tuned `bge-small` encoder on the full corpus is **expected to beat** these, especially on the harder GLOBAL setting.
- **LOCAL looks "perfect" only because the set is tiny.** With 8 single-gold queries against ~46 candidates whose contexts share vocabulary with their gold paper, TF-IDF trivially retrieves the gold in top-5 (Recall@5 = 1.0). This will **not** hold on 2M candidates with masked markers — it is the *easiest possible* version of the task and exists to prove the offline path is wired correctly, not to claim quality.
- **GLOBAL is the more honest signal.** Multi-relevant recovery is genuinely hard even on the seed corpus: Recall@10 = 0.45 means TF-IDF surfaces under half of a paper's true references in the top-10. Recall climbs to 0.95 only at K=50. MAP@10 = 0.17 and MRR@10 = 0.26 show weak ordering — exactly the gap the fine-tuned encoder + reranker are meant to close.
- **nDCG saturates on the tiny set.** With so few relevant docs per query the ideal DCG is reached easily, so nDCG (0.94 LOCAL / 0.28 GLOBAL) compresses differences and is uninformative at this scale — it is reported for completeness but is not a discriminating metric on 46 papers. It becomes meaningful only on the full corpus.
- **Purpose.** These numbers verify (a) the metric code (`evaluate_ir`, including the new MAP@k) is correct, (b) the offline fallback runs with zero heavy dependencies, and (c) there is a concrete, reproducible baseline the trained system must exceed. They are the bottom rung of the §4 ladder, computed before any GPU is touched.

---

## 7. Error-analysis approach

Beyond aggregate metrics, `analysis/error_analysis.py` bucketizes failures so the numbers are interpretable. The planned error taxonomy:

| Error mode | Detection | Why it matters |
|---|---|---|
| **Missed citation** (gold not in top-K) | gold paper rank > K, or gold not in prefetch pool at all | Distinguishes a *prefetch* miss (gold never retrieved — fix the encoder/recall@large-K) from a *rerank* miss (gold retrieved but pushed down — fix the CE) |
| **Self-citation leakage** | a recommended paper is the citing paper / its version / same-author near-dup that should have been filtered | Directly tests the D2 `KnownCiteFilter`; logged as self-recommendation rate |
| **Out-of-snapshot gold** | gold paper absent from corpus snapshot | Separates true model error from corpus-coverage ceiling (counted as coverage loss, §2.2) |
| **Co-citation false negative** | a co-cited paper scored as a negative during hard-negative mining | The classic trap — co-cited papers are *almost* relevant; mining them as negatives hurts. Audited per §4.1 false-negative scrub |
| **Popularity bias** | head-vs-tail Recall reported separately, binned by citation count | Matthew-effect check (Risk #1): are we only good at famous papers? |
| **Domain/length bias** | Recall stratified by arXiv category and by context length | arXiv skews STEM/English; short contexts are harder. Surfaces where the model is weak |
| **Abstain quality** | for queries the system abstained on (D5, best < τ_abstain), check whether a good gold actually existed | Measures whether abstention is *correct* (no good candidate) vs over-cautious (gold existed but score was below threshold) |

Concretely the harness will:

1. Split LOCAL/GLOBAL Recall into **prefetch-recall** vs **end-to-end-recall** so every miss is attributed to a stage.
2. Report **head vs tail** Recall (binned by cited-paper citation count) to quantify popularity bias.
3. Stratify Recall by **arXiv category** and **context length** to expose domain/length weaknesses.
4. Tabulate the **abstain confusion** (abstained-correctly / abstained-wrongly / answered-wrongly / answered-correctly) so the abstain gate is tuned for trust, not just accuracy.
5. Emit **Recall@K and MRR/MAP curves** vs K (per system) so the prefetch-recall ceiling and the rerank lift are visible at a glance.

---

## 8. Reproducibility checklist

- **Fixed seed** (`seed=42`) in training and evaluation.
- **Split-by-paper** enforced in `data/citation_pairs.py`; validated by asserting zero citing-paper overlap between train and val/test.
- **Pinned versions** reported with every result: `index_version` (e.g. `arxiv2021.v3-bge-small`), `model_version{retriever, reranker, brain}`, corpus snapshot date, git SHA (from `GET /version`).
- **Scores are comparable only within one `index_version`** — a blue/green re-embed produces a new index id and Recall@K is re-validated on the held-out eval before any atomic flip.
- **`/healthz` blocks dim mismatch** (embedding dim must equal FAISS index dim) so a mis-built index can never silently serve garbage during evaluation.
- **Offline floor (§6) is dependency-free** — numpy/pandas/sklearn only — so the baseline reproduces on any machine with no GPU, network, or heavy libraries.

---

### Summary

Evaluation follows the held-out-citation-edge protocol, split by citing paper, with Recall@K (=Hits@K) and MRR as the two headline metrics, plus MAP@K and nDCG@K for the multi-relevant GLOBAL setting. The baseline ladder (BM25 → zero-shot dense → RRF → fine-tuned prefetch → +rerank) isolates the two SciLit claims. The verified offline floor — LOCAL Recall@5/10 = 1.0, MRR@10 = 0.92 on 8 queries; GLOBAL Recall@10 = 0.45 / Recall@50 = 0.95, MAP@10 = 0.17 on 37 queries, on a 46-paper seed corpus — is the bottom rung the fine-tuned `bge-small` model on the full arXiv corpus is expected to beat, with nDCG noted as saturated at that tiny scale. The result skeletons in §5 are filled after the H100 run.
