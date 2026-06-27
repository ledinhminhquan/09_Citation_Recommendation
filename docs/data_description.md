# P09 — Citation Recommendation System — Data Description Document

> **Section I.4 — Data Description.** Author: Le Dinh Minh Quan (student 23127460). Course: NLP in Industry — final assignment, project **P09**. Companion to `docs/DESIGN_BRIEF.md` (the single source of truth). Reference systems: **SciLit** (ACL 2023 demo, [arXiv:2306.03535](https://arxiv.org/abs/2306.03535)) and **Local Citation Recommendation with HAtten** (Gu et al., ECIR 2022, [arXiv:2112.01206](https://arxiv.org/abs/2112.01206)). All Hugging Face ids verified on the Hub on **2026-06-26** under user `ledinhminhquan`.

---

## 1. Scope and the central data principle

P09 recommends papers to **cite** from a large candidate pool, in two modes that share one fine-tuned encoder:

- **LOCAL** — anchor is a single citation-context sentence/window (the masked text around a citation marker, optionally + the citing paper's title/abstract) → the **specific cited paper** (usually a single ground-truth).
- **GLOBAL** — anchor is the whole query paper (title + abstract) → the **set of papers it should cite** (multi-relevant).

The system follows SciLit's **Prefetch → Rerank** architecture: dense (`bge-small`/`scincl` + FAISS) ∥ BM25 → RRF fuse → self/duplicate filter → gated cross-encoder rerank → abstain gate. This is implemented in the `citerec` package.

### 1.1 The honest data principle (read this first)

There is a hard separation in this project between **where candidate papers come from** and **where the citation supervision comes from**:

| Concern | Source | Why |
|---|---|---|
| **Candidate pool** (what we retrieve *from*) | `gfissore/arxiv-abstracts-2021` (CC0) | ~2.0M arXiv papers with title + abstract. **It has NO citation edges** — it is pure metadata. |
| **Citation supervision** (what teaches "X cites Y") | `allenai/scirepeval` `cite_prediction` (GLOBAL) + `saier/unarXive_citrec` (LOCAL) | These bundle the candidate text *with the citation edge*, so training never depends on the arXiv corpus having edges. |
| **Evaluation** (held-out true edges) | `BeIR/scidocs` (+ qrels), `mteb/scidocs-reranking`, `unarXive_citrec` test split | Real cite-relevance judgements. |

> **The limitation stated plainly:** `gfissore/arxiv-abstracts-2021` is a candidate pool, not a labelled citation dataset. Every "paper A cites paper B" label used to train and evaluate the recommender comes from `scirepeval` and `unarXive_citrec`, both of which carry the cited paper's text alongside the edge. Where we need citation pairs anchored specifically to the arXiv corpus (no permissive ready-made set covers arXiv broadly), we **synthesize** them and clearly label them as weak/warm-up supervision — never as evaluation gold. This mirrors the same honesty applied to P08's synthetic title→abstract pairs.

---

## 2. Data sources and licensing

All language content is **English**. The corpus and supervision are STEM/scientific-text-heavy (arXiv-centric, with `unarXive_citrec` being computer-science-only). Licensing is tracked carefully because the **shippable default path must stay permissive** while research-only sources are flagged and kept out of any redistributable artifact.

### 2.1 Candidate corpus (retrieval target + offline base)

| Field | Value |
|---|---|
| **id** | `gfissore/arxiv-abstracts-2021` |
| **Role** | CORPUS (candidate pool) + offline-fallback base + GLOBAL eval source |
| **License** | **CC0-1.0** (public domain dedication — fully permissive, shippable) |
| **Size** | ~2.0M papers |
| **Language** | English |
| **Schema** | `id, submitter, authors, title, comments, journal-ref, doi, abstract, report-no, categories[], versions[]` |
| **Citation edges?** | **NO** — pure metadata. This is the candidate pool only. |

This corpus is what FAISS and BM25 index, and what `GET /related/{paper_id}` neighbours come from. It also doubles as the offline base. Its **coverage ceiling is 2021** and it is arXiv-only (limitation tracked in §7).

### 2.2 Citation supervision (training labels)

| id / config | Role | License | Size | Schema notes |
|---|---|---|---|---|
| `allenai/scirepeval` cfg `cite_prediction` | **GLOBAL train — PRIMARY** (smoke/standard) | **ODC-BY** (benchmark-level; S2ORC/S2AG terms) → **flag research-only for redistribution** | train **676.1K** / val 143.7K triplets | cols `query`/`pos`/`neg`, each a struct `{doc_id, title, abstract, sha, corpus_id}`. `neg` is a **pre-mined hard negative**. Drop-in MNRL triplet. |
| `allenai/scirepeval` cfg `cite_prediction_new` | GLOBAL train — SCALE | ODC-BY → research-only redistribution | train **6.2M** / val 176.4K (~14.3 GB) | graded triplets; `neg.score ∈ {-1,0,1}` hard-negative grade |
| `allenai/scirepeval` cfg `cite_prediction_aug2023refresh` | GLOBAL train — refresh variant | ODC-BY | train 475.7K | same triplet schema |
| `saier/unarXive_citrec` | **LOCAL train + eval — PRIMARY for local mode** | **CC-BY-SA-4.0** (permissive with share-alike) | train **1.9M** / val 225.3K / test 225.1K paragraphs | cols `_id, text (context paragraph), marker, marker_offsets, label (OpenAlex id of cited paper)`. **CS-only**; markers normalized. **Target is only an OpenAlex id → must hydrate title+abstract via OpenAlex API or a join to the corpus.** Only verified permissive HF source of true (context → cited) pairs. |
| `sentence-transformers/specter` cfg `triplet` | GLOBAL train — drop-in ST triplets (fast smoke path) | **UNVERIFIED-LICENSE** (no card tag; SPECTER/SciDocs-derived) → research-only | 684.1K triplets | anchor/positive/negative = **titles only** |

> **`cite_prediction` is the primary supervision** because it is the largest verified, schema-clean, drop-in triplet set (`query`/`pos`/`neg`) and needs **zero preprocessing** to feed `MultipleNegativesRankingLoss`. Its ODC-BY benchmark terms inherit S2ORC/S2AG restrictions, so it is **flagged research-only for redistribution** — it may train an experimental checkpoint but the weights are not shipped as a permissive artifact unless re-derived from permissive sources.

### 2.3 Evaluation datasets (held-out true edges)

| id | Role | License | Size | Schema notes |
|---|---|---|---|---|
| `BeIR/scidocs` (+ `BeIR/scidocs-qrels`) | **EVAL — retrieval (GLOBAL, BEIR Citation-Prediction)** | **CC-BY-SA-4.0** | corpus 25.7K, queries 1.0K | corpus `(_id, title, text)`; queries `(_id, title, text)`; qrels = cite relevance |
| `mteb/scidocs-reranking` | EVAL — rerank (GLOBAL) | (no tag; SciDocs/BeIR-derived, treat as CC-BY-SA) | test 4.0K / val 4.0K | `query` (title), `positive[]`, `negative[]` (titles) |
| `allenai/scirepeval` cfg `scidocs_view_cite_read` | EVAL — cite/coview/coread proximity (GLOBAL) | ODC-BY | eval 142.0K, 8 cols | preview schema before relying on it |
| `allenai/scirepeval` cfg `high_influence_cite` | EVAL/train — influential-cite (secondary) | ODC-BY | train 58.6K / val 7.4K / eval 1.2K | secondary signal |
| `saier/unarXive_citrec` test split | EVAL — LOCAL single-gold (Recall@K = Hits@K) | CC-BY-SA-4.0 | test 225.1K paragraphs | held-out LOCAL contexts |

### 2.4 Offline seed corpus (zero-network fallback)

| Field | Value |
|---|---|
| **Artifact** | `src/citerec/data/samples.py` → `seed_corpus.jsonl` |
| **Role** | Lets the whole package import and run end-to-end with **only numpy/pandas/sklearn** (no torch/faiss/sentence-transformers/transformers/datasets/anthropic, no network) |
| **Size** | ~46 NLP papers (design target ~200–500), with hand-set citation links + local-context sentences |
| **Schema** | `{id, title, abstract, authors, fields, year, cited_ids}` plus a few hand-curated local-context sentences |
| **License** | Hand-authored metadata for our own seed set (no upstream redistribution constraint) |

The seed corpus is the **only** data carrying real citation edges that we author ourselves: a small NLP citation graph used to exercise `evaluate_ir` (Recall@k / MRR / nDCG / MAP) offline and to drive the degraded fallbacks (TF-IDF dense, sklearn BM25-lite, cosine rerank).

### 2.5 Explicitly excluded as primary supervision

These are documented here so reviewers know they were considered and rejected (per the brief's "avoid as primary" table):

| id | Why excluded |
|---|---|
| `allenai/scicite` | citation-**intent** classification (method/background/result), not recommendation; license `unknown`. Auxiliary signal at most. |
| `copenlu/citeworth` | citation-**detection** (is a sentence cite-worthy?), not recommendation. **CC-BY-NC-4.0 → research-only**; usable only for the optional cite-need gate, never in a commercial path. |
| ACL-ARC | citation-intent; not a permissive standalone HF dataset (Semantic Scholar terms). |
| `ragrawal36/etd-s2orc-citations-*-hard-neg-sft` | **UNVERIFIED — broken parquet, no card, no license.** Do not use. |
| `allenai/specter`, `allenai/specter2`, `allenai/specter_triplets`, `saier/unarXive-2024` | **Not found on Hub** as datasets. SPECTER triplets live only at `sentence-transformers/specter`; SPECTER2 is a *model*. |
| ACL-200 / RefSeer / arXiv(CitationRec) / FullTextPeerRead | Canonical LOCAL benchmarks but **UNVERIFIED on HF Hub**; distributed via the nianlonggu GitHub repos (download scripts) with schema `{citing_title, citing_abstract, local_context}`. Fetch there as research-use cross-checks only. |

### 2.6 Licensing summary (permissive vs research-only)

```
PERMISSIVE (shippable default path)
  corpus     gfissore/arxiv-abstracts-2021        CC0-1.0
  eval       BeIR/scidocs (+ qrels)               CC-BY-SA-4.0
  LOCAL sup. saier/unarXive_citrec                CC-BY-SA-4.0   (share-alike)
  encoders   BAAI/bge-small-en-v1.5               MIT
             malteos/scincl                       MIT
             allenai/specter2_base                Apache-2.0
  reranker   cross-encoder/ms-marco-MiniLM-L6-v2  Apache-2.0

RESEARCH-ONLY (flagged; kept out of any redistributable artifact)
  scirepeval cite_prediction / *_new / refresh    ODC-BY  (S2ORC/S2AG terms)
  sentence-transformers/specter (triplet)         no license tag
  allenai/scibert_scivocab_uncased (reranker base) no license tag
  copenlu/citeworth (optional cite-need gate)     CC-BY-NC-4.0
```

> **License hygiene policy:** the HF Space and any shipped checkpoint run on the permissive column only. ODC-BY / no-tag / CC-BY-NC sources may produce experimental research checkpoints and ablation numbers, but their weights/derivatives are not redistributed. The CC-BY-SA share-alike of `unarXive_citrec` and `BeIR/scidocs` is honoured by keeping derived artifacts under a compatible license and attributing the source.

---

## 3. Preprocessing and cleaning

The same **section-tag prefix scheme** is applied to queries and documents so the encoder sees consistent structure. Both modes use one encoder; they differ only in how the anchor is pooled.

### 3.1 Document (candidate) text

Each candidate paper is normalized in `data/corpus.py` into:

```
Paper{ id, title, abstract, authors, fields (= categories),
       year (parsed from versions/id), cited_ids }
```

- **Positive / candidate doc text:** `"[TITLE] {title} [ABS] {abstract}"`.
- **Abstract truncation:** abstract truncated to **~250 words** (the "mild positive truncation" anti-overfit rule — stops the model memorizing abstract tails).
- A simpler `text = "title. abstract"` form is also available for BM25 / lexical indexing.

### 3.2 Anchor (query) text and marker masking

```
LOCAL  anchor = "[CONTEXT] {left_context} {right_context} [TITLE] {citing_title} [ABS] {citing_abstract}"
GLOBAL anchor = "[TITLE] {citing_title} [ABS] {citing_abstract}"
```

- **Marker masking (critical):** the citation marker (`[1]`, `(Smith, 2019)`, etc.) is stripped/replaced with a neutral token **`[CIT]` / `[MASK]`** so the model cannot cheat by reading the marker. Done in `ContextParser` (state S0). The `[CITATION]` / `[CITE]` marker is stripped before embedding at inference time too — its presence is what confirms LOCAL mode.
- **Local-context windowing:** the context window is trimmed to **~200 chars** (HAtten keeps 200 chars around the marker; the brief also references ~240 chars / ≤ 60 words as the LOCAL/GLOBAL routing threshold `τ_ctx`). The window keeps left + right context around the masked marker.
- **Output of S0:** a typed `Query{citing_title?, citing_abstract?, local_context?, marker_span?, already_cited_ids}`.

### 3.3 Deduplication

- **Corpus dedup:** drop duplicate arXiv versions; collapse `(title, authors)` near-duplicates.
- **Candidate dedup at serving time** (`KnownCiteFilter`, S3/D2): dedup by `(title, authors)`, keeping the highest-RRF instance; drop self-cites (id match, or title cosine ≥ **0.95** + author overlap, or same arXiv base version) and `already_cited_ids` (unless GLOBAL with `show_existing`).

### 3.4 False-negative scrub (the dangerous case)

When mining hard negatives, **co-citations are the classic trap**: a paper the anchor also legitimately cites must not be sampled as a "negative." Therefore, during iterative hard-negative mining:

1. Prefetch top-K (K≈50–100) with the current checkpoint.
2. **Remove the gold cited paper AND any other true citation of the anchor** before sampling negatives.
3. Sample the remaining lexically/semantically close-but-wrong papers.

This scrub runs in `data/citation_pairs.py` and is the single biggest quality lever (HAtten's train → re-embed → re-prefetch loop).

### 3.5 OpenAlex hydration (LOCAL pairs)

`saier/unarXive_citrec` gives only the cited paper's **OpenAlex id** as `label`. Preprocessing hydrates each id to `title + abstract` via the OpenAlex API (or a join to the candidate corpus) so the positive doc text can be built. Rows whose target cannot be hydrated are dropped and counted as coverage loss.

---

## 4. Pair / triplet construction (three positive streams)

Supervision is assembled in `data/citation_pairs.py` from three streams, mixed and **clearly weighted**:

| Stream | Source | License | Strength | Use |
|---|---|---|---|---|
| 1. Real paper→paper edges | `scirepeval` `cite_prediction` (676K; `cite_prediction_new` 6.2M for scale) | ODC-BY (research) | **Strong** | GLOBAL-style supervision; drop-in `(anchor=query, positive=pos, negative=neg)` |
| 2. Real LOCAL (context→cited) | `saier/unarXive_citrec` | CC-BY-SA-4.0 | **Strong** | only verified permissive (context → cited) pairs; CS-only |
| 3. Mined/synthetic weak positives | `gfissore/arxiv-abstracts-2021` (CC0) | CC0 | **Weak / warm-up only** | mine same-fine-grained-category + high-embedding-similarity pseudo-co-citations; synthesize arXiv-anchored LOCAL pairs |

**Synthetic LOCAL construction (stream 3, weak supervision):** take a citing abstract's sentence most similar (BM25/embedding) to a real `scirepeval` cited neighbour, mask the marker, and use the cited paper as a **pseudo-positive**. These are labelled synthetic, down-weighted, and used for warm-up only. **Evaluation is always on real held-out edges** (`unarXive_citrec` / `scidocs`), never on synthetic pairs.

**Hard negatives:** Round 0 = the `neg` already in `cite_prediction` + BM25 top-K over the corpus **minus the gold**; Round 1+ = iterative re-prefetch with the current checkpoint, with the false-negative scrub of §3.4. With MNRL, in-batch negatives + 1 explicit mined hard negative per anchor; `BatchSamplers.NO_DUPLICATES` ensures a true positive never appears as another row's in-batch negative.

The resulting `datasets.Dataset` has columns `["anchor","positive","negative"]` (triplet) or `["anchor","positive"]` (pairs, in-batch negatives only).

---

## 5. Train / validation / test split rationale

### 5.1 Split by **citing paper**, not by edge

The cardinal rule: **no paper that appears in validation/test may appear in any training pair.** Splitting naively by individual citation edge would leak — the same citing paper (and its abstract/context phrasing) would straddle train and val, inflating metrics. Therefore:

- **Split unit = citing paper** (and, where available, **time**), not the citation edge.
- A held-out **5%** of citing papers form the validation hold-out (per the brief).
- The candidate pool at eval = **full corpus minus the citing paper and its versions**.
- Targets that fall outside the corpus snapshot are dropped from the gold set and **counted as coverage loss** (not silently ignored).

### 5.2 Cross-domain holdout

Beyond the per-paper split, a few arXiv categories are **held out entirely** to test cross-domain generalization (anti-overfitting checklist). This guards against the encoder memorizing within-category citation idioms.

### 5.3 Where each split comes from

| Mode | Train | Validation / Test |
|---|---|---|
| GLOBAL | `scirepeval` `cite_prediction` train (676.1K) | `cite_prediction` val (143.7K); end-to-end eval on `BeIR/scidocs` + qrels, `mteb/scidocs-reranking` |
| LOCAL | `unarXive_citrec` train (1.9M) | `unarXive_citrec` val (225.3K) / test (225.1K); ACL-200/RefSeer/arXiv from GitHub as research-use cross-checks |

The in-training IR evaluator (`InformationRetrievalEvaluator`, name `citerec-val`) selects the best checkpoint by **`eval_citerec-val_cosine_ndcg@10`** — an IR metric, never `eval_loss` (MNRL loss keeps dropping while retrieval quality plateaus).

---

## 6. Dataset sizes and languages (at a glance)

| Dataset | Split | Size | Language | Domain |
|---|---|---|---|---|
| `gfissore/arxiv-abstracts-2021` | corpus | ~2.0M papers | English | arXiv (STEM, through 2021) |
| `scirepeval` `cite_prediction` | train / val | 676.1K / 143.7K triplets | English | scientific (S2ORC) |
| `scirepeval` `cite_prediction_new` | train / val | 6.2M / 176.4K (~14.3 GB) | English | scientific |
| `saier/unarXive_citrec` | train / val / test | 1.9M / 225.3K / 225.1K paragraphs | English | computer science (CS-only) |
| `sentence-transformers/specter` (triplet) | train | 684.1K triplets | English | scientific (titles) |
| `BeIR/scidocs` (+ qrels) | corpus / queries | 25.7K / 1.0K | English | scientific |
| `mteb/scidocs-reranking` | test / val | 4.0K / 4.0K | English | scientific |
| `scirepeval` `scidocs_view_cite_read` | eval | 142.0K | English | scientific |
| `scirepeval` `high_influence_cite` | train / val / eval | 58.6K / 7.4K / 1.2K | English | scientific |
| `seed_corpus.jsonl` (offline) | all | ~46 NLP papers | English | NLP (hand-curated) |

---

## 7. Handling missing, noisy, and biased data

### 7.1 Missing data

| Issue | Handling |
|---|---|
| `unarXive_citrec` gives only an OpenAlex id, no text | Hydrate to title+abstract via OpenAlex API / corpus join (§3.5); drop unhydratable rows, count as coverage loss. |
| Cited target outside the 2021 corpus snapshot | Removed from gold and counted as coverage loss — never silently dropped (§5.1). |
| arXiv corpus has no citation edges | By design: supervision comes from `scirepeval` + `unarXive_citrec`, which bundle candidate text with the edge (§1.1). |
| No permissive ready-made arXiv-anchored LOCAL set | Synthesize weak pairs, clearly labelled, warm-up only; evaluate on real edges (§4). |
| Missing API key / offline | Falls back to `seed_corpus.jsonl` + numpy/pandas/sklearn path; brain auto-disabled. |

### 7.2 Noisy data

- **Marker leakage** scrubbed by masking (`[CIT]`/`[MASK]`) so the model cannot read the answer off the marker (§3.2).
- **Duplicate versions / near-duplicate titles** removed at corpus build and at serving (§3.3).
- **False-negative co-citations** scrubbed during hard-negative mining (§3.4).
- **Marker normalization:** `unarXive_citrec` markers are already normalized upstream.
- **Truncation** of abstracts (~250 words) limits tail-memorization noise.

### 7.3 Biased data and its mitigations

The corpus and supervision skew STEM, English, and arXiv. The brief's risk register drives the mitigations:

| Bias | Effect | Mitigation |
|---|---|---|
| **Popularity / Matthew effect** | dense+BM25 over-rank highly-cited papers, burying niche/new work | report citation-count distribution + long-tail coverage; optional popularity-debiasing (down-weight by log citation count); evaluate **head vs tail Recall separately** |
| **Self-citation gaming** | GLOBAL trivially returns the citing paper; authors phrase context to surface own work | `exclude_self` **on by default**; cap same-author fraction; log self-recommendation rate |
| **Coverage / recency** | corpus ends 2021, arXiv-only (no post-2021, no non-arXiv venues/books) | display `index_version` + snapshot date; banner "corpus = arXiv through 2021"; blue/green re-embed; never claim exhaustiveness |
| **Domain / language bias** | arXiv skews STEM/English; SciNCL/SPECTER2 CS-heavy; `unarXive_citrec` is CS-only | state scope limits; report **per-category Recall**; do not deploy cross-discipline without re-eval |
| **Missing-citation false confidence** | a ranked list is returned even when no good citation exists | **score-threshold abstain** (LOCAL τ=0.35, GLOBAL τ=0.25) instead of forcing top-k; always return verifiable `paper_id` + snippet |

### 7.4 Query privacy (a data-handling, not just modelling, concern)

LOCAL context is **unpublished manuscript prose**. The retrieval and rerank paths run **fully local** — no network on the core path, no raw-context logging when the brain is off. The optional LLM brain (`claude-opus-4-8`) is **opt-in, OFF by default**, auto-disabled without `ANTHROPIC_API_KEY`, and gated behind a per-request privacy banner. This prevents pre-publication text from leaking to an external API.

---

## 8. The honest limitation, restated for graders

To be unambiguous, the most important data caveat of this project:

> **`gfissore/arxiv-abstracts-2021` contains no citation edges.** It is exclusively the *candidate pool* (and the offline base). It cannot, by itself, teach the model what cites what.
>
> All "A cites B" supervision comes from **`allenai/scirepeval` `cite_prediction`** (GLOBAL paper→paper edges, ODC-BY → research-only) and **`saier/unarXive_citrec`** (LOCAL context→cited edges, CC-BY-SA-4.0). Both datasets carry the *cited paper's text* alongside the edge, so training is self-contained and does **not** depend on the arXiv corpus having edges.
>
> For citation pairs anchored specifically to the arXiv corpus — for which no permissive ready-made dataset exists — we **synthesize** local contexts (mask a real cited-paper context onto an arXiv abstract sentence), label them as **weak / warm-up-only** supervision, down-weight them, and **evaluate exclusively on real held-out edges** (`unarXive_citrec` test, `BeIR/scidocs` + qrels). This is the same honesty applied to P08's synthetic title→abstract pairs.

---

## 9. Data flow summary

```
                    ┌──────────────────────────────┐
  TRAINING          │  scirepeval cite_prediction  │  GLOBAL edges (676.1K)   [ODC-BY → research]
  SUPERVISION       │  unarXive_citrec             │  LOCAL  edges (1.9M)     [CC-BY-SA-4.0]
                    │  + synthetic (weak, labelled)│  arXiv-anchored warm-up  [from CC0 corpus]
                    └───────────────┬──────────────┘
                                    │  mask markers, ~200-char window, hydrate OpenAlex ids,
                                    │  ~250-word truncation, false-negative scrub,
                                    │  split by CITING PAPER (5% holdout), dedup
                                    ▼
                    ┌──────────────────────────────┐
                    │  context→cited bi-encoder     │  MNRL, NO_DUPLICATES sampler
                    │  (+ optional CE reranker)     │  select on eval_citerec-val_cosine_ndcg@10
                    └───────────────┬──────────────┘
                                    ▼
  CANDIDATE POOL    ┌──────────────────────────────┐
  (no edges)        │  arxiv-abstracts-2021 (CC0)   │ → FAISS dense + BM25 indices
                    └───────────────┬──────────────┘
                                    ▼
  EVALUATION        ┌──────────────────────────────┐
  (held-out edges)  │  unarXive_citrec test (LOCAL) │  Recall@K=Hits@K, MRR
                    │  BeIR/scidocs + qrels (GLOBAL)│  Recall@K, MAP@K, nDCG@K
                    │  mteb/scidocs-reranking       │  rerank quality
                    └──────────────────────────────┘

  OFFLINE FALLBACK  seed_corpus.jsonl (~46 NLP papers, hand-set edges) → numpy/pandas/sklearn
```

---

*End of Data Description Document (Section I.4). See `docs/DESIGN_BRIEF.md` for the full architecture, training plan, agent FSM (D1–D5), deployment, metrics, and ethics.*
