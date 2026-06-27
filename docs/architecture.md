# P09 — Citation Recommendation System — System Architecture

> **Project:** P09 — Citation Recommendation System (NLP-in-Industry final assignment)
> **Author:** Le Dinh Minh Quan — student 23127460
> **Package:** `citerec` (`src/citerec/`)
> **Reference designs:** SciLit (Gu et al., ACL 2023 demo, [arXiv:2306.03535](https://arxiv.org/abs/2306.03535)) and Local Citation Recommendation with HAtten (Gu et al., ECIR 2022, [arXiv:2112.01206](https://arxiv.org/abs/2112.01206)).
> **Companion document:** `docs/DESIGN_BRIEF.md` (verified HF ids, training plan, agent FSM, metrics, ethics — the single source of truth this document implements).

This document describes the **technical architecture** of the system as built: the end-to-end component stack, the per-request data flow, the repository module map, the artifacts loaded at startup, and the offline-fallback design that lets the package import and run with nothing but `numpy` / `pandas` / `scikit-learn`.

---

## 1. Design goals (what the architecture must satisfy)

| Goal | How the architecture meets it |
|---|---|
| **SciLit Prefetch → Rerank** as the core pipeline | `CiteEngine` exposes dense (bi-encoder + FAISS/numpy) + BM25 prefetch fused by RRF, then a **gated** cross-encoder rerank. |
| **Two query modes, one trained encoder** | `CitationAgent` routes between **LOCAL** (citation-context sentence → cited paper) and **GLOBAL** (query paper → reference set); both pool the same citation-edge-supervised bi-encoder. |
| **Deterministic, traceable agent** | A finite-state machine (FSM) with decisions **D1–D6**; every transition is timed and logged to a `ToolTrace`. Same input + same index + brain off ⇒ identical output. |
| **Runs anywhere** | Heavy deps (`torch`, `faiss`, `sentence-transformers`, `transformers`, `datasets`, `anthropic`) are **lazy-imported**. With none present the package degrades to TF-IDF + identity reranker over a seed corpus. |
| **Honest about citation supervision** | The arXiv corpus (`gfissore/arxiv-abstracts-2021`, CC0) has **no citation edges** — it is the candidate pool only. Real edges come from `allenai/scirepeval` `cite_prediction` (GLOBAL) and `saier/unarXive_citrec` (LOCAL). |
| **License-clean default path** | Corpus CC0 · `BAAI/bge-small-en-v1.5` MIT · `cross-encoder/ms-marco-MiniLM-L6-v2` Apache-2.0 · `malteos/scincl` MIT · `allenai/specter2_base` Apache-2.0. Research-only artifacts (`scirepeval`=ODC-BY, `scibert`=no-license) are flagged and kept out of any shippable model. |

---

## 2. End-to-end component diagram

```
                          P09 Citation Recommendation — runtime stack

  ┌──────────────────────── CLIENTS ─────────────────────────┐
  │   citerec CLI        Gradio UI          curl / HTTP        │
  │  (recommend/related  (LOCAL paragraph   (POST /recommend,  │
  │   /index/serve)       + GLOBAL title)    GET /related/{id})│
  └───────────────┬───────────────┬──────────────────┬────────┘
                  │               │                  │
                  ▼               ▼                  ▼
        ┌──────────────────────────────────────────────────────┐
        │                FastAPI process (api/main.py)          │
        │  POST /recommend   GET /related/{id}                  │
        │  GET  /healthz     GET /version                       │
        │  schemas.py (pydantic)   dependencies.py (singletons) │
        │  ui.py (Gradio, mounted at /)                         │
        └───────────────────────────┬──────────────────────────┘
                                     │  Query{context,title,abstract,
                                     │        mode,already_cited_ids,options}
                                     ▼
        ┌──────────────────────────────────────────────────────┐
        │        CitationAgent  (agent/citation_agent.py)       │
        │     deterministic FSM — decisions D1 … D6             │
        │  S0 PARSE → S1 DETECT_MODE(D1) → S2 PREFETCH →        │
        │  S3 FILTER_KNOWN(D2) → S4 COVERAGE_GATE(D3,loop≤2) →  │
        │  S5 RERANK_GATE(D4) → S6 DECIDE_ABSTAIN(D5) →         │
        │  S7 PRESENT(+D6 generate)                             │
        │  state.py · policy.py · tools.py · ToolTrace          │
        │            ┌───────────────┴──────────────┐           │
        │            ▼                              ▼            │
        │   LLMBrain (optional)            (rule policy always)  │
        │   llm_orchestrator.py            clamps brain to a     │
        │   claude-opus-4-8, OFF default   closed legal set      │
        └───────────────────────────┬──────────────────────────┘
                                     │  primitives: prefetch / rerank / filter
                                     ▼
        ┌──────────────────────────────────────────────────────┐
        │            CiteEngine  (search/engine.py)             │
        │   SciLit prefetch → rerank + self-cite/dup filter     │
        │                                                       │
        │   ┌── dense bi-encoder ──┐   ┌── BM25 ──┐             │
        │   │ retriever.py         │   │ bm25.py  │             │
        │   │ bge-small / scincl / │   │ rank_bm25│             │
        │   │ specter2  (768/384d) │   │ /sklearn │             │
        │   │ vector_store.py      │   └────┬─────┘             │
        │   │  FAISS | numpy       │        │                   │
        │   └────────┬─────────────┘        │                   │
        │            └──── RRF fuse (k=60) ──┘  hybrid.py        │
        │                      │                                │
        │                      ▼                                │
        │            cross-encoder reranker (reranker.py)       │
        │            ms-marco-MiniLM-L6-v2 | identity fallback   │
        │                      │                                │
        │            self-cite / duplicate / known filter       │
        └───────────────────────────┬──────────────────────────┘
                                     │  reads
                                     ▼
        ┌──────────────────────────────────────────────────────┐
        │   CANDIDATE CORPUS + META STORE  (data/corpus.py)     │
        │   Paper{id,title,abstract,authors,fields,year,        │
        │         cited_ids}; text = "title. abstract"          │
        │   • full:  gfissore/arxiv-abstracts-2021 (CC0, ~2.0M) │
        │   • demo:  cs.CL slice baked into the Space            │
        │   • offline: data/samples.py seed_corpus (~46 papers  │
        │              + hand-set citation graph + contexts)    │
        │   model_registry.py → index_version, model_version{}  │
        └──────────────────────────────────────────────────────┘
```

**Layering principle.** Each layer talks only to the one below it through a stable contract: clients speak HTTP/CLI args, the agent speaks the `Query`/`Candidate`/`ToolResult` dicts, the engine speaks `Paper` objects and ranked candidate lists. Swapping the encoder, the index backend, or the reranker never touches the agent or the API.

---

## 3. Data flow for a single `/recommend` request

The trace below follows the worked example from the design brief (§5.4):
`context = "Recent transformer rerankers improve precision but are too slow for [CITATION]."`, `citing_title = "Efficient Two-Stage Citation Recommendation"`, `mode = "auto"`, `exclude_self = true`.

| # | State | Tool | What happens | Decision (rule outcome) |
|---|---|---|---|---|
| 0 | **S0 PARSE_CONTEXT** | `ContextParser` | Strip/mask the `[CITATION]`/`[CITE]` marker → `[CIT]`; trim `local_context` to ~200 chars; emit `Query{citing_title, citing_abstract?, local_context, marker_span, already_cited_ids}`. | — |
| 1 | **S1 DETECT_MODE** | `ModeDetector` | `local_context` present, 11 words ≤ τ_ctx (60) ⇒ **LOCAL**. Build `query_text` = masked context + title. | **D1** → LOCAL |
| 2 | **S2 PREFETCH** | `DensePrefetch` ∥ `BM25Prefetch` → `RRFFuse` | Dense top-N=200 (FAISS/bge or numpy) **and** BM25 top-200, fused by **RRF (k=60)**. `rrf_top1 = 0.71`, `overlap_frac = 0.32`, pool = 200. | — |
| 3 | **S3 FILTER_KNOWN** | `KnownCiteFilter` | Drop self-cite (id match, or title cos ≥ 0.95 + author overlap, or same arXiv-base version); drop `already_cited_ids` (unless GLOBAL & `show_existing`); dedup by (title, authors). Here `dropped_self = 1`, 3 duplicate versions collapsed. | **D2** |
| 4 | **S4 COVERAGE_GATE** | `CoverageGate` | `cov = f(rrf_top1, pool_size, overlap_frac)`. `0.71 ≥ 0.40`, pool 196 ≥ 30, overlap 0.32 ≥ 0.15 ⇒ **not fired**. (If low: WIDEN N 200→500→1000, expand ≤3 keywords, re-fuse; loop ≤ `max_widen = 2`.) | **D3** → no widen |
| 5 | **S5 RERANK_GATE** | `CrossRerank` | `margin = 0.71 − 0.68 = 0.03 < τ_margin (0.05)` ⇒ **ambiguous → rerank ON**. CE scores top **Kr = 100** (LOCAL); lifts `arxiv:1706.03762` to **0.8123**. | **D4** → rerank |
| 6 | **S6 DECIDE_ABSTAIN** | `DecideAbstain` | `best = 0.8123 ≥ τ_abstain (LOCAL 0.35)` ⇒ **emit** ranked list, truncated where score drops > τ_gap. | **D5** → answer |
| 7 | **S7 PRESENT** | `CiteGenerator` (gated) | `generate` off ⇒ rule-based stub only: `"...too slow for inference (Vaswani et al., 2017)."` | **D6** → list-only |

**Response assembly.** `api/main.py` maps the agent's `JobState` into the `/recommend` JSON: `candidates[]` (with `paper_id`, `score`, `prefetch_score`, `reranked`, `reason`, `snippet`), `mode`, `citation_sentence_stub`, `decisions{}` (the rule/brain choices), `timings_ms{}` (per-stage `embed/faiss/bm25/rrf/rerank/brain/total`), `index_version`, and `model_version{}`.

**Determinism.** With the brain off there is no network call on the core path; identical input + identical `index_version` ⇒ byte-identical ranking. The brain (`claude-opus-4-8`) may only **propose a value from a closed legal set** at D1–D6; `policy.py` clamps to bounds and the rule wins on policy disagreement.

---

## 4. Repository module map

Package `src/citerec/` mirrors the P08 `scisearch` shape (~70% ported verbatim). Each module's single responsibility:

### Configuration & infrastructure

| Module | Responsibility |
|---|---|
| `config.py` | Dataclass config tree: `AppConfig` aggregating `DataConfig` (corpus = `gfissore/arxiv-abstracts-2021`, scirepeval/unarXive ids), `ModelConfig` (encoder id, dim, index type), `RerankerConfig`, `CitationConfig` (LOCAL/GLOBAL flags, self-cite & already-cited filter flags, thresholds τ_ctx/τ_abstain/τ_margin), `AgentConfig`, `ServingConfig`. `ensure_dirs()` creates artifact dirs. |
| `cli.py` | Typer/argparse CLI: `recommend`, `related`, `index build`, `serve`, `train-reranker`. `--json` emits the exact `/recommend` body; human mode prints a table. |
| `logging_utils.py` | `get_logger`, `JsonlLogger` (per-query JSONL trace), timing helpers. |

### Data layer

| Module | Responsibility |
|---|---|
| `data/corpus.py` | Load + normalize the candidate corpus → `Paper{id, title, abstract, authors, fields(=categories), year, cited_ids}`; `text = "title. abstract"`. `load_corpus(cfg)` selects full/demo/seed. |
| `data/citation_pairs.py` | **NEW** — build real citation edges: `(query, pos, neg)` from scirepeval `cite_prediction`; `(context → cited)` LOCAL pairs from `unarXive_citrec` (hydrate OpenAlex `label` id → title+abstract); synthetic local-context construction (clearly labelled weak supervision); hard-negative mining (BM25 top-K minus gold + iterative re-prefetch with **false-negative scrub** for co-citations). |
| `data/samples.py` | `seed_corpus.jsonl` (~46 NLP papers + hand-set citation links + local-context sentences) for **zero-network offline runs**. |
| `data/download_dataset.py` | Dataset loaders retargeted at `allenai/scirepeval` `cite_prediction`, `BeIR/scidocs` (+ qrels), `saier/unarXive_citrec`. |

### Model layer

| Module | Responsibility |
|---|---|
| `models/retriever.py` | Bi-encoder wrapper; `load_dense_retriever(cfg, prefer="dense"|"tfidf")` loads the citation-fine-tuned checkpoint (bge-small 384d / scincl / specter2 768d) or the TF-IDF fallback. |
| `models/vector_store.py` | Dense index — **FAISS** (IVFFlat/IVFPQ/HNSW for ~2M vectors) or numpy brute-force fallback; **guards encoder-dim == index-dim** (refuses to serve on mismatch). |
| `models/bm25.py` | `BM25Retriever` over title+abstract (`rank_bm25`, else sklearn BM25-lite). |
| `models/reranker.py` | Cross-encoder (`ms-marco-MiniLM-L6-v2`) + `IdentityReranker` fallback; scores (context, candidate) pairs. |
| `models/model_registry.py` | Versioning/metadata: `index_version` (e.g. `arxiv2021.v3-bge-small`), `model_version{retriever, reranker, brain}`, corpus snapshot date, git SHA. |

### Search / engine layer

| Module | Responsibility |
|---|---|
| `search/hybrid.py` | `rrf_fuse` (Reciprocal Rank Fusion, k=60) and minmax fusion over ranked lists. |
| `search/engine.py` | **`CiteEngine`** — holds corpus + dense + BM25 + reranker; exposes the SciLit prefetch → rerank primitives plus `normalize_title` self-cite/duplicate detection. `from_config()` wires everything and lazy-loads models. |
| `search/expand.py` | Query expansion (≤3 keywords from abstract tokens) used by the coverage-gate WIDEN branch. |

### Agent layer

| Module | Responsibility |
|---|---|
| `agent/state.py` | `JobState`, `JobStatus`, `ToolTrace` — FSM scaffolding (steps, trace entries, per-tool timing). |
| `agent/policy.py` | The deterministic decision rules D1–D6; clamps any brain proposal to its closed legal set and to hard floors (e.g. `τ_hard = 0.15` for abstain). |
| `agent/tools.py` | The typed stage tools (`ContextParser`, `ModeDetector`, `DensePrefetch`, `BM25Prefetch`, `RRFFuse`, `KnownCiteFilter`, `CoverageGate`, `CrossRerank`, `DecideAbstain`, `CiteGenerator`); each returns `{ok, data, meta, error}`. |
| `agent/citation_agent.py` | **NEW** — **`CitationAgent`**, the PREFETCH → FILTER → RERANK → ABSTAIN FSM with mode routing; `recommend(context, citing_title, citing_abstract, mode, exclude_ids, top_k)` drives S0→S7 and emits a `JobState`. |
| `agent/llm_orchestrator.py` | Optional **`LLMBrain`** (`claude-opus-4-8`, OFF by default); `propose(decision_id, context, legal)` always returns a value inside `legal`. |

### Training & evaluation

| Module | Responsibility |
|---|---|
| `training/train_retriever.py` | `(context/citing → cited)` MNRL fine-tune (`MultipleNegativesRankingLoss`, `CachedMNRL` on low VRAM) over pairs from `citation_pairs.py`; bge/scincl/specter2 bases; GPU-adaptive (bf16+tf32 on Ampere+, fp16 on T4). |
| `training/train_reranker.py` | **NEW** — cross-encoder fine-tune on (context, candidate, label) triplets from the prefetcher's top-K (`BinaryCrossEntropyLoss`). |
| `training/metrics.py` | `evaluate_ir` — Recall@K / MRR / nDCG@K **+ MAP@K** (GLOBAL multi-relevant). |
| `training/evaluate.py` | Eval loop over citation eval sets (unarXive test, BeIR/scidocs, scidocs-reranking). |
| `training/tune.py` | Threshold / hyper-parameter tuning loop. |

### Analysis, serving & ops

| Module | Responsibility |
|---|---|
| `analysis/latency.py` | Latency harness — p50/p95 `total_ms`, per-stage breakdown vs rerank cost. |
| `api/schemas.py` | Pydantic request/response models for `/recommend`, `/related`, `/healthz`, `/version`. |
| `api/dependencies.py` | Process-wide singletons (engine, agent, registry) loaded once at startup. |
| `api/main.py` | FastAPI app: `POST /recommend`, `GET /related/{paper_id}`, `GET /healthz`, `GET /version`. |
| `api/ui.py` | Gradio UI (LOCAL paragraph + GLOBAL title/abstract, controls, "Why this paper?" expander, privacy banner). |
| `api/app_combined.py` | Mounts FastAPI + Gradio on `:7860` for the HF Space / `citerec serve`. |
| `autoreport/`, `monitoring/`, `grading/`, `automation/` | Report/slides generation, drift monitoring, rubric checklist, end-to-end autopilot build runner. |

---

## 5. Artifacts loaded at startup

`api/dependencies.py` builds the singletons once; `CiteEngine.from_config()` and `CitationAgent.__init__` lazy-load models so import never requires GPU libs.

| Artifact | Source | When loaded | Failure handling |
|---|---|---|---|
| **Corpus + meta store** | `gfissore/arxiv-abstracts-2021` (full), baked cs.CL slice (demo), or `seed_corpus.jsonl` (offline) | At engine build | Falls back to seed corpus if dataset/`INDEX_URI` absent. |
| **Dense index** | FAISS index keyed by `index_version` (dim = encoder dim) | At engine build | numpy brute-force if `faiss` missing; `/healthz` **refuses to serve on dim mismatch**. |
| **Bi-encoder** | fine-tuned `citerec-bge-small-ft` (or scincl/specter2) | First dense prefetch (lazy) | TF-IDF retriever if `sentence-transformers`/`torch` missing. |
| **BM25 index** | built over title+abstract | At engine build | sklearn BM25-lite if `rank_bm25` missing. |
| **Cross-encoder** | `cross-encoder/ms-marco-MiniLM-L6-v2` | First rerank (lazy, gated) | `IdentityReranker` (keeps RRF order) if `transformers` missing. |
| **LLM brain** | `claude-opus-4-8` via `anthropic` | Only if `use_brain=true` **and** `ANTHROPIC_API_KEY` set | Auto-disabled → rule-only decisions, `decisions.brain_used = false`. |
| **Registry** | `model_registry.py` | At startup | Surfaced in `/healthz` and `/version`. |

`GET /healthz` reports `{status, index_version, model_version, n_papers, degraded_mode}` and **blocks dim mismatch** before accepting traffic; blue/green re-embed builds a new `index_version`, validates Recall@K on held-out eval, then atomically flips.

---

## 6. Offline-fallback design

The package **imports and runs end-to-end with only `numpy` / `pandas` / `scikit-learn`** — no `torch`, `faiss`, `sentence-transformers`, `transformers`, `datasets`, or `anthropic`, and no network. Every heavy dependency is lazy-imported behind a guard, and every tool has a degraded path.

```
                 PERMISSIVE / FULL PATH                 OFFLINE FALLBACK
  corpus      gfissore/arxiv-abstracts-2021    →  data/samples.py seed_corpus.jsonl (~46 papers)
  dense       bge-small/scincl + FAISS         →  TfidfVectorizer + sklearn cosine NN
  lexical     rank_bm25                        →  sklearn BM25-lite over title+abstract
  rerank      ms-marco-MiniLM-L6-v2 CE         →  sklearn cosine over (context,candidate) TF-IDF
              (gated by D4)                        (IdentityReranker — keeps RRF order)
  brain       claude-opus-4-8 (opt-in)         →  auto-disabled: rule-only decisions,
                                                    template "(Author, Year)" stub
  metrics     evaluate_ir over real edges      →  evaluate_ir over seed hand-set citation edges
```

The fallback is **not a stub** — it executes the same FSM (D1–D6), the same RRF fusion, the same self-cite/duplicate filter, and the same abstain logic, only with lighter backends. This guarantees the agent, API, CLI, and grading harness are testable on a laptop with no model downloads, and it is the path the HF Space uses when no `ANTHROPIC_API_KEY` is present.

**Honest data note (carried into the architecture):** the arXiv corpus has **no citation edges**, so the offline `evaluate_ir` runs against the seed corpus's hand-set citation graph; real supervision/eval uses scirepeval (GLOBAL) and unarXive_citrec (LOCAL), both of which bundle the candidate text so training never depends on the arXiv corpus.

---

## 7. Cross-cutting concerns

- **Determinism & traceability.** Every state transition appends a `ToolTrace{tool, ok, latency_ms, summary, error}`; the rule value, the brain value, and the chosen value are all recorded at each decision point, so any recommendation is fully auditable.
- **Latency budget.** Prefetch (FAISS) is single-digit ms; the **gated** cross-encoder dominates (~70 ms / 200 pairs on GPU) and is skipped when D4 deems the ranking unambiguous; the brain adds seconds and is strictly opt-in.
- **Privacy.** LOCAL context is unpublished manuscript prose; retrieval and rerank are fully local with no network on the core path. The brain is OFF by default, gated behind per-request consent and a privacy banner, and raw context is not logged when the brain is off.
- **Self-citation & duplicates.** `exclude_self` is on by default — candidates matching the citing id, a near-exact title (cos ≥ 0.95 + author overlap), or the same arXiv base version are dropped before ranking.
- **Versioning.** Scores are comparable only within one `index_version`; `/version` pins `index_version`, `model_version{}`, git SHA, corpus snapshot date, and build time.

---

*This architecture document reflects the system as built: the `citerec` package with a `CitationAgent` FSM over a `CiteEngine` (dense bge-small/scincl + BM25 + RRF → gated cross-encoder rerank → self-cite/duplicate/known filter → abstain gate), LOCAL and GLOBAL modes over the `gfissore/arxiv-abstracts-2021` (CC0) candidate corpus, with a fully functional numpy/pandas/sklearn offline fallback over a ~46-paper seed corpus.*
