# P09 — Citation Recommendation System — Data Card

> **Project:** P09, "NLP in Industry" final assignment — Le Dinh Minh Quan (student 23127460).
> **System:** package `citerec` — a SciLit-style **prefetch → rerank** citation recommender. Prefetch = dense bi-encoder (`bge-small` 384-d / `scincl` 768-d) + BM25 fused with RRF (k=60) → gated cross-encoder rerank → self-citation/duplicate filter → score-threshold abstain gate. Two modes: **LOCAL** (citation-context sentence → cited paper) and **GLOBAL** (query paper → reference set).
> **Reference designs:** SciLit (nianlonggu, ACL 2023 demo, [arXiv:2306.03535](https://arxiv.org/abs/2306.03535)) + Local Citation Recommendation w/ HAtten (Gu et al., ECIR 2022, [arXiv:2112.01206](https://arxiv.org/abs/2112.01206)).
> **All ids verified on the HF Hub on 2026-06-26** under user `ledinhminhquan` unless explicitly flagged.

This card documents **every dataset the project touches**, the **role** each plays (corpus / train / eval / offline), its **license and redistribution status**, its **schema**, and its **known biases**. It closes with an **AVOID** list of datasets that look relevant but must not be used as the recommendation label, and a consolidated **redistribution-hygiene** summary that maps directly onto the license-clean default deployment path.

---

## 0. Role taxonomy & license legend

| Role | Meaning in P09 |
|---|---|
| **CORPUS** | The candidate pool that recommendations are drawn from; what the FAISS + BM25 indices are built over. |
| **TRAIN** | Provides the supervised signal (citation edges) used to fine-tune the bi-encoder and/or cross-encoder. |
| **EVAL** | Held-out benchmark used for Recall@K / MRR / MAP@K / nDCG@K reporting; never seen in training. |
| **OFFLINE** | Tiny in-repo data for the zero-network fallback path (no torch/faiss/datasets/network). |

| License | Redistribution status in this project |
|---|---|
| **CC0-1.0** | Public-domain dedication — fully shippable (corpus + bake into HF Space demo index). |
| **MIT / Apache-2.0** | Permissive — shippable (applies to **models**, not the datasets below). |
| **CC-BY-SA-4.0** | Share-alike attribution — usable & redistributable **with attribution + share-alike**; derived indices/eval dumps must carry the same license. |
| **ODC-BY** | Open Data Commons Attribution at the benchmark level, but the underlying records sit under **S2ORC / S2AG (Semantic Scholar) terms** → **flag research-only for redistribution**; do not bundle raw records into a shippable artifact. |
| **CC-BY-NC-4.0** | Non-commercial — **research-only**, never in a commercial/shippable path. |
| **No license tag / unknown** | Treat as **research-only** until the source confirms a license. |

> **Honest data note (load-bearing).** The CORPUS (`gfissore/arxiv-abstracts-2021`) has **no citation edges** — it is pure metadata and serves only as the candidate pool and offline base. All real citation **supervision** comes from `allenai/scirepeval::cite_prediction` (GLOBAL, paper→paper) and `saier/unarXive_citrec` (LOCAL, context→cited). Both training sources **bundle the candidate text**, so training never depends on the arXiv corpus. For arXiv-anchored LOCAL pairs there is no permissive ready-made set, so those are **synthesized and clearly labeled weak supervision**, then evaluated on real held-out edges.

---

## 1. `gfissore/arxiv-abstracts-2021` — CORPUS / offline base / GLOBAL eval pool

| Field | Value |
|---|---|
| **HF id** | `gfissore/arxiv-abstracts-2021` |
| **Link** | https://huggingface.co/datasets/gfissore/arxiv-abstracts-2021 |
| **Role** | **CORPUS** (candidate pool the recommender returns from) + **offline-fallback base** + GLOBAL-eval candidate pool |
| **License** | **CC0-1.0** (public domain) — fully shippable, bakeable into the HF Space demo index |
| **Verified** | YES (2026-06-26) |
| **Size** | ~2.0M papers (arXiv metadata snapshot through 2021) |
| **Redistribution** | **Allowed (CC0).** Demo index slice (e.g. a `cs.CL` subset) baked into the Docker image / HF Space; full index pulled via env `INDEX_URI`. |

**Schema (columns):**

| Column | Type | Notes |
|---|---|---|
| `id` | str | arXiv id (e.g. `1706.03762`) |
| `submitter` | str | |
| `authors` | str | raw author string |
| `title` | str | |
| `comments` | str | |
| `journal-ref` | str | |
| `doi` | str | |
| `abstract` | str | candidate text body |
| `report-no` | str | |
| `categories` | list[str] | arXiv categories → mapped to `Paper.fields` |
| `versions` | list | versioned timestamps → `year` parsed from here / from id |

In `citerec`: normalized by `data/corpus.py` into `Paper{id, title, abstract, authors, fields(=categories), year, cited_ids}` with `text = "title. abstract"`. **`cited_ids` is empty for this source** — the corpus carries no edges.

**Known biases & limitations:**
- **No citation edges** — metadata only; cannot supply supervision (this is *the* reason scirepeval / unarXive are needed).
- **Recency cutoff: ends 2021.** No post-2021 work; surfaced to users via `index_version` + a "corpus = arXiv through 2021" banner (Risk #3).
- **arXiv-only / STEM-English skew** — no books, no non-arXiv venues, under-represents humanities and non-English work (Risk #9).
- **Popularity skew** in any dense/BM25 retrieval over it (Matthew effect, Risk #1).

---

## 2. `allenai/scirepeval` — citation supervision (GLOBAL train) + auxiliary eval

`scirepeval` is a multi-config benchmark; P09 uses several of its configs. **Benchmark license is ODC-BY**, but records derive from S2ORC/S2AG → **flag research-only for redistribution** across all configs below. Verified 2026-06-26.

- **Link:** https://huggingface.co/datasets/allenai/scirepeval

### 2a. config `cite_prediction` — PRIMARY GLOBAL supervision (smoke / standard)

| Field | Value |
|---|---|
| **Config** | `cite_prediction` |
| **Role** | **TRAIN — primary citation supervision (GLOBAL, paper→paper)** for the smoke/standard run |
| **License** | ODC-BY (benchmark) → **research-only for redistribution** (S2ORC/S2AG terms) |
| **Size** | train **676.1K** / val **143.7K** triplets |
| **Redistribution** | **Do NOT bundle raw records** into a shippable artifact; trained weights are fine to ship (model weights are not the dataset). |

**Schema (columns):** `query`, `pos`, `neg` — each a struct `{doc_id, title, abstract, sha, corpus_id}`. `neg` is a **pre-mined hard negative**.

**Use in `citerec`:** drops straight into `MultipleNegativesRankingLoss` as `(anchor=query, positive=pos, negative=neg)` with **zero preprocessing** (built in `data/citation_pairs.py`). This is paper→paper (GLOBAL-style) supervision with one explicit hard negative per anchor.

**Known biases:** pre-mined `neg` may occasionally be a **false negative** (an actual co-citation) → false-negative scrub applied during iterative hard-negative refresh; inherits S2ORC popularity/field skew.

### 2b. config `cite_prediction_new` — GLOBAL supervision (scale)

| Field | Value |
|---|---|
| **Role** | TRAIN — citation supervision at scale |
| **License** | ODC-BY → research-only redistribution |
| **Size** | train **6.2M** / val **176.4K** graded triplets (~14.3 GB) |
| **Schema** | same triplet schema; `neg.score ∈ {-1, 0, 1}` = hard-negative grade |
| **Use** | scale-up path (graded negatives); same MNRL drop-in. |

### 2c. config `cite_prediction_aug2023refresh` — GLOBAL supervision (refresh variant)

| Field | Value |
|---|---|
| **Role** | TRAIN — refreshed-edges variant |
| **License** | ODC-BY → research-only redistribution |
| **Size** | train **475.7K**; same triplet schema |
| **Use** | alternative/refresh edge set (newer citations). |

### 2d. config `scidocs_view_cite_read` — auxiliary GLOBAL eval

| Field | Value |
|---|---|
| **Role** | **EVAL** — cite / coview / coread proximity (GLOBAL) |
| **License** | ODC-BY → research-only redistribution |
| **Size** | eval **142.0K**, 8 columns |
| **Caveat** | **preview the schema before relying on it** (8 cols; proximity-graded). |

### 2e. config `high_influence_cite` — influential-cite (secondary)

| Field | Value |
|---|---|
| **Role** | EVAL / optional TRAIN — influential-citation signal (secondary) |
| **License** | ODC-BY → research-only redistribution |
| **Size** | train **58.6K** / val **7.4K** / eval **1.2K** |
| **Use** | secondary signal only; not a primary label. |

---

## 3. `saier/unarXive_citrec` — PRIMARY LOCAL supervision (context → cited)

| Field | Value |
|---|---|
| **HF id** | `saier/unarXive_citrec` |
| **Link** | https://huggingface.co/datasets/saier/unarXive_citrec |
| **Role** | **TRAIN + EVAL — primary LOCAL supervision** (the only verified **permissive** HF source of true *context → cited paper* pairs) |
| **License** | **CC-BY-SA-4.0** — usable & **redistributable with attribution + share-alike** (derived dumps carry the same license) |
| **Verified** | YES (2026-06-26) |
| **Size** | train **1.9M** / val **225.3K** / test **225.1K** paragraphs (CS-only) |

**Schema (columns):**

| Column | Type | Notes |
|---|---|---|
| `_id` | str | record id |
| `text` | str | the **context paragraph** (where the citation marker sits) |
| `marker` | str | the in-text citation marker (normalized) |
| `marker_offsets` | — | character spans of the marker(s) in `text` |
| `label` | str | **OpenAlex id** of the cited paper — **target is only an id, not text** |

**Critical hydration step:** the `label` is an **OpenAlex work id only**. The cited paper's **title + abstract must be hydrated** via the OpenAlex API (or joined to the corpus) before it can be used as a positive document. Handled in `data/citation_pairs.py`.

**Use in `citerec`:** real LOCAL pairs `(context paragraph → cited paper)`. Anchor text follows the masked-context scheme:
`LOCAL anchor = "[CONTEXT] {left_context} {right_context} [TITLE] {citing_title} [ABS] {citing_abstract}"` with the marker masked to `[CIT]`/`[MASK]` so the model cannot cheat off it (HAtten keeps **200 chars around the marker**). **test split** is the held-out LOCAL evaluation source (single-gold → Recall@K = Hits@K).

**Known biases & limitations:**
- **CS-only** — covers computer science; do not generalize LOCAL quality to other disciplines without re-eval (Risk #9).
- **Markers normalized** — marker styles homogenized; real-manuscript marker variety not fully represented.
- **OpenAlex-id targets** — coverage loss when a cited OpenAlex work has no abstract / is out of corpus snapshot (counted as coverage loss in the eval protocol).
- Inherits arXiv/full-text popularity skew.

---

## 4. `BeIR/scidocs` (+ `BeIR/scidocs-qrels`) — PRIMARY GLOBAL retrieval eval

| Field | Value |
|---|---|
| **HF id** | `BeIR/scidocs` (+ qrels `BeIR/scidocs-qrels`) |
| **Link** | https://huggingface.co/datasets/BeIR/scidocs |
| **Role** | **EVAL — retrieval (GLOBAL), BEIR Citation-Prediction task** |
| **License** | **CC-BY-SA-4.0** — redistributable with attribution + share-alike |
| **Verified** | YES (2026-06-26) |

**Schema:**

| Split | Columns | Size |
|---|---|---|
| corpus | `_id`, `title`, `text` | **25.7K** |
| queries | `_id`, `title`, `text` | **1.0K** |
| qrels | query-id, corpus-id, relevance | cite-relevance labels |

**Use in `citerec`:** standard held-out GLOBAL retrieval benchmark. Query = citing-paper text; relevant set = its cited papers in the qrels. Drives Recall@{10,20,50}, MAP@10, nDCG@10, MRR in the GLOBAL results table.

**Known biases:** small, curated SciDocs slice (CS-leaning); single canonical benchmark — report alongside `unarXive_citrec` and reranking eval to avoid over-fitting reporting to one set.

---

## 5. `mteb/scidocs-reranking` — GLOBAL rerank eval

| Field | Value |
|---|---|
| **HF id** | `mteb/scidocs-reranking` |
| **Link** | https://huggingface.co/datasets/mteb/scidocs-reranking |
| **Role** | **EVAL — reranking stage (GLOBAL)** |
| **License** | **no explicit tag**; SciDocs/BeIR-derived → treat as **CC-BY-SA** (share-alike attribution), redistributable with attribution |
| **Verified** | YES (2026-06-26) |
| **Size** | test **4.0K** / val **4.0K** |

**Schema (columns):** `query` (paper **title**), `positive[]` (cited titles), `negative[]` (non-cited titles).

**Use in `citerec`:** evaluates the **cross-encoder rerank stage** in isolation (`CrossEncoderRerankingEvaluator`-style). Confirms that adding the reranker lifts ranking quality over prefetch-only — the central SciLit claim.

**Known biases:** **title-only** query and candidates (no abstract) → a thinner signal than full LOCAL/GLOBAL inputs; use as a rerank sanity check, not the headline.

---

## 6. Offline seed corpus — `data/samples.py` (OFFLINE fallback)

| Field | Value |
|---|---|
| **Location** | `src/citerec/data/samples.py` → emits `seed_corpus.jsonl` |
| **Role** | **OFFLINE** — zero-network end-to-end run (no torch / faiss / sentence-transformers / transformers / datasets / anthropic) |
| **License** | **In-repo, project-authored** — hand-curated metadata of public papers (titles/abstracts/links); ships with the repo |
| **Size** | **~46 NLP papers** + a hand-set **citation graph** + **8 local-context sentences** |
| **Redistribution** | **Shippable** — bundled in the package so `import citerec` works with only numpy/pandas/sklearn. |

**Schema (per paper record in `seed_corpus.jsonl`):**

| Field | Notes |
|---|---|
| `id` | paper id (e.g. `arxiv:1706.03762`) |
| `title` | |
| `abstract` | |
| `authors` | list[str] |
| `fields` | categories (e.g. `cs.CL`) |
| `year` | int |
| `cited_ids` | **hand-set citation links** — the offline citation graph |

Plus **8 hand-written local-context sentences** (sentence + masked marker + gold cited id) to exercise the LOCAL path and `evaluate_ir` (+MAP) offline.

**Use in `citerec`:**
- **Corpus:** the ~46-paper pool for the degraded `DensePrefetch` (sklearn `TfidfVectorizer` + cosine NN) and BM25-lite fallback.
- **Metrics:** `evaluate_ir` (Recall@k / MRR / nDCG / MAP@k) runs over the hand-set citation edges with pure numpy.
- **Agent:** the 8 local contexts drive the full FSM (D1–D5) offline, including abstain.

**Known biases (intentional):** tiny and curated (a recognizable NLP "canon") — for plumbing/demo/CI only, **never** a quality claim. Real numbers come from `unarXive_citrec` / `BeIR/scidocs`.

---

## 7. Optional / smoke-path datasets (use only as flagged)

### `sentence-transformers/specter` config `triplet` — drop-in ST smoke triplets

| Field | Value |
|---|---|
| **HF id** | `sentence-transformers/specter` (config `triplet`) |
| **Role** | TRAIN — fast smoke-test path (drop-in ST triplets) |
| **License** | **UNVERIFIED / no card tag** (SPECTER/SciDocs-derived) → **research-only until confirmed**; do not ship |
| **Verified** | YES (id exists) |
| **Size** | **684.1K** triplets |
| **Schema** | `anchor` / `positive` / `negative` (all **titles**) |
| **Note** | fastest "does training run?" path; **title-only** (weaker than real edges). Keep out of any redistributable model claim. |

---

## 8. AVOID — datasets that look relevant but must NOT be the recommendation label

These are excluded as the **citation-recommendation target**. Some are the wrong *task* (intent/detection, not recommendation), some are license-blocked, and some are simply not on the Hub.

| id / name | Why excluded | License / status | Allowed use, if any |
|---|---|---|---|
| `allenai/scicite` | citation **intent** classification (method / background / result) — **not recommendation** | license `unknown` | at most an auxiliary intent signal; **never** the rec label |
| `copenlu/citeworth` | citation **detection** (is this sentence cite-worthy?) — **not recommendation** | **CC-BY-NC-4.0 → research-only** | only the *optional* cite-need gate, **never** in a commercial/shippable path |
| ACL-ARC | citation-**intent**; not a permissive standalone HF dataset (Semantic Scholar terms) | not redistributable | not a retrieval target |
| `ragrawal36/etd-s2orc-citations-*-hard-neg-sft` | **broken parquet, no card, no license** | **UNVERIFIED — broken** | **do NOT use** |
| `nianlonggu/*` (SciLit / Local-Citation-Recommendation checkpoints) | **no such datasets/checkpoints on the HF Hub** (`huggingface.co/nianlonggu` → 404) | not on Hub | **never hardcode a `nianlonggu/...` HF id — it will 404**; fetch SciLit weights via the GitHub download scripts (research-use) |
| `allenai/specter`, `allenai/specter2`, `allenai/specter_triplets`, `saier/unarXive-2024` | **not found on Hub as datasets** | n/a | SPECTER triplets live only at `sentence-transformers/specter`; SPECTER2 is a *model*, not a dataset |
| ACL-200 / RefSeer / arXiv(CitationRec) / FullTextPeerRead | canonical LOCAL benchmarks, **UNVERIFIED on HF Hub** | Semantic Scholar / repo terms → research-use | LOCAL cross-check **only**, fetched via nianlonggu GitHub download scripts; schema `{citing_title, citing_abstract, local_context}` |

---

## 9. Redistribution-hygiene summary (maps to the deployment path)

The **license-clean default path** ships only the permissive lane; everything else is research-only and stays out of any shippable artifact.

| Dataset / config | Role | License | Shippable in HF Space? |
|---|---|---|---|
| `gfissore/arxiv-abstracts-2021` | CORPUS / offline base | **CC0-1.0** | **YES** (demo index slice baked in) |
| offline seed corpus (`samples.py`) | OFFLINE | project-authored | **YES** (bundled) |
| `saier/unarXive_citrec` | TRAIN+EVAL (LOCAL) | **CC-BY-SA-4.0** | YES with **attribution + share-alike** on derived dumps |
| `BeIR/scidocs` (+qrels) | EVAL (GLOBAL) | **CC-BY-SA-4.0** | YES with attribution + share-alike (eval artifact) |
| `mteb/scidocs-reranking` | EVAL (rerank) | CC-BY-SA (derived, no tag) | YES with attribution (eval artifact) |
| `allenai/scirepeval::cite_prediction` (+ `_new`, `_aug2023refresh`, `scidocs_view_cite_read`, `high_influence_cite`) | TRAIN / aux EVAL | **ODC-BY → research-only redistribution** (S2ORC/S2AG) | **NO raw records** — train weights ship, raw data does not |
| `sentence-transformers/specter::triplet` | TRAIN (smoke) | **unverified / no tag** | **NO** — research-only smoke path |
| AVOID list (§8) | — | NC / unknown / not-on-Hub | **NO** |

**Net:** the shippable demo stands entirely on **CC0 corpus + CC-BY-SA eval + permissive MIT/Apache models** (bge MIT, ms-marco-MiniLM Apache, scincl MIT, specter2 Apache). Training may *use* the ODC-BY scirepeval edges (research-use) — the resulting fine-tuned **weights** ship, but the **raw scirepeval records, citeworth (CC-BY-NC), scibert (no license tag), and `sentence-transformers/specter` (no tag)** are all flagged research-only and excluded from any redistributable bundle (Risk #10, license hygiene).

---

*Verified on the Hugging Face Hub on 2026-06-26 under user `ledinhminhquan`. Sizes and schemas are as reported by the Hub on that date; preview before relying on any field, especially the multi-column `scidocs_view_cite_read` eval config and the OpenAlex-id hydration step for `unarXive_citrec`.*
