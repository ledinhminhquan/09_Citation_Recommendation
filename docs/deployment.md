# P09 — Citation Recommendation System — Deployment (Section I.6)

> Author: Le Dinh Minh Quan (23127460) — NLP-in-Industry final assignment, project **P09 — Citation Recommendation System**.
> Reference design: **SciLit** (ACL 2023 demo, nianlonggu) + **Local Citation Recommendation w/ HAtten** (Gu et al., ECIR 2022). Package: `citerec`.
> This document specifies how the system is **served, packaged, and operated**. It reflects the system as actually built: `citerec` = prefetch (dense **BAAI/bge-small-en-v1.5** + BM25 + RRF) → gated cross-encoder rerank (**cross-encoder/ms-marco-MiniLM-L6-v2**) → self-citation/duplicate filter → abstain gate, in **LOCAL** and **GLOBAL** modes, with an optional **`claude-opus-4-8` brain that is OFF by default**.

---

## 1. Deployment overview

The system is shipped as a **single FastAPI process** that reuses the P08 "scisearch" serving stack, plus a **Gradio UI**, a **`citerec` CLI**, and a **Docker / docker-compose / Hugging Face Space (Docker SDK)** packaging path. All four front-ends call the *same* `citerec.search.engine` + `citerec.agent.cite_agent` core, so behaviour is identical across surfaces.

Three design rules govern every deployment decision:

1. **The hot path is FAISS dense prefetch and it is always on.** BM25 and the cross-encoder reranker are gated; the LLM brain is opt-in and OFF by default.
2. **Heavy dependencies are lazy-imported.** The package imports and answers requests with only `numpy`/`pandas`/`scikit-learn` (TF-IDF dense fallback, sklearn BM25-lite, sklearn-cosine rerank, mock retriever over the seed corpus). `torch`, `faiss`, `sentence-transformers`, `transformers`, `datasets`, `anthropic` are all optional. This is what lets the HF Space and the CI image boot in seconds without a GPU.
3. **The default served path is license-clean.** Corpus `gfissore/arxiv-abstracts-2021` (**CC0-1.0**); retriever base `BAAI/bge-small-en-v1.5` (**MIT**); reranker `cross-encoder/ms-marco-MiniLM-L6-v2` (**Apache-2.0**). Research-only assets (`allenai/scirepeval` = ODC-BY/research-redistribution, `allenai/scibert_scivocab_uncased` = no-license, `saier/unarXive_citrec` = CC-BY-SA-4.0) are used **only at training time**, never baked into the shipped serving image.

```
                          P09 deployment topology

   ┌────────────┐   ┌────────────┐   ┌──────────────┐
   │ Gradio UI  │   │   CLI      │   │ HTTP clients │
   │ (:7860)    │   │ citerec    │   │ curl / SDK   │
   └─────┬──────┘   └─────┬──────┘   └──────┬───────┘
         │                │                 │
         └────────────────┼─────────────────┘
                          ▼
              ┌───────────────────────────┐
              │  FastAPI  (api/main.py)   │  POST /recommend
              │  uvicorn  :7860           │  GET  /related/{id}
              │  schemas.py / deps.py     │  GET  /healthz /version
              └─────────────┬─────────────┘
                            ▼
              ┌───────────────────────────┐
              │  CiteAgent FSM            │  S0..S7, decisions D1–D5(+D6)
              │  (agent/cite_agent.py)    │
              └─────────────┬─────────────┘
                            ▼
   ┌──────────────────────────────────────────────────────┐
   │ search/engine.py  =  SciLit Prefetch+Rerank           │
   │  ┌──────────┐  ┌────────┐  ┌─────┐  ┌──────────────┐  │
   │  │ FAISS    │  │ BM25   │  │ RRF │  │ CrossEncoder │  │
   │  │ (dense)  │∥ │(lexical│→ │k=60 │→ │ (gated)      │  │
   │  │ HOT PATH │  │ gated) │  └─────┘  └──────────────┘  │
   │  └──────────┘  └────────┘                             │
   └──────────────────────────────────────────────────────┘
                            │
         ┌──────────────────┴──────────────────┐
         ▼                                      ▼
  index_version="arxiv2021.v3-bge-small"   Brain claude-opus-4-8
  (FAISS + BM25 + corpus parquet)          OFF unless ANTHROPIC_API_KEY
```

---

## 2. FastAPI service

The service is defined in `citerec/api/main.py`, with request/response models in `api/schemas.py` (Pydantic) and shared singletons (engine, agent, registry) wired through `api/dependencies.py`. The engine, indices, and model registry are loaded **once at startup** (`lifespan`/`startup` hook) and held as process-global singletons; per-request handlers are stateless.

### 2.1 `POST /recommend`

The primary endpoint. Accepts a citation context and/or a citing paper's title+abstract and returns a ranked list of papers to cite.

**Request**

```jsonc
{
  "context": "Recent transformer rerankers improve precision but are too slow for [CITATION].",
  "citing_title": "Efficient Two-Stage Citation Recommendation",   // optional
  "citing_abstract": "We present a prefetch-rerank pipeline ...",   // optional
  "mode": "auto",                 // "local" | "global" | "auto"
  "top_k": 10,
  "options": {
    "rerank": true,               // allow the gated cross-encoder (D4 still decides if it fires)
    "use_brain": false,           // opt-in LLM brain; ignored if no ANTHROPIC_API_KEY
    "exclude_self": true,         // drop the citing paper itself (default ON)
    "prefetch_k": 200,            // dense/BM25 pool size before fusion
    "min_year": null,
    "max_year": null,
    "categories": ["cs.CL"]       // optional arXiv-category scope
  }
}
```

| Field | Type | Default | Meaning |
|---|---|---|---|
| `context` | string \| null | null | Manuscript passage where the citation belongs. The `[CITATION]`/`[CITE]` marker is masked to `[CIT]` before embedding (so the model cannot cheat off it). Presence of `context` confirms LOCAL. |
| `citing_title` | string \| null | null | Title of the manuscript being written (anchor signal in both modes). |
| `citing_abstract` | string \| null | null | Abstract of the manuscript (primary GLOBAL anchor). |
| `mode` | enum | `"auto"` | Routing override. `auto` runs decision **D1** (see §2.1.1). |
| `top_k` | int | 10 | Number of recommendations returned after the abstain gate. |
| `options.rerank` | bool | true | Permits the gated cross-encoder. **D4** still decides whether it actually runs (margin/pool-size predicate). |
| `options.use_brain` | bool | false | Enables the `claude-opus-4-8` brain to *propose* values at decision points. Silently forced to `false` when `ANTHROPIC_API_KEY` is unset. |
| `options.exclude_self` | bool | true | Self-citation filter (D2): drop candidates whose id == citing id, near-exact title (cos ≥ 0.95 + author overlap), or same arXiv base version. |
| `options.prefetch_k` | int | 200 | Pool size for dense and BM25 before RRF. Capped by coverage gate (D3) widening up to N=2000. |
| `options.min_year` / `max_year` | int \| null | null | Recency filter against the parsed `year`. |
| `options.categories` | string[] \| null | null | Restrict the candidate pool to these arXiv categories (drives index-shard selection, §6.3). |

**Response**

```jsonc
{
  "candidates": [{
    "paper_id": "arxiv:1706.03762", "title": "Attention Is All You Need",
    "authors": "Vaswani et al.", "year": 2017,
    "score": 0.8123, "prefetch_score": 0.71, "reranked": true,
    "reason": "Context mentions transformer rerankers; seminal transformer paper.",
    "snippet": "...the Transformer, based solely on attention mechanisms..."
  }],
  "mode": "local",
  "abstained": false,
  "citation_sentence_stub": "...too slow for inference (Vaswani et al., 2017).",
  "decisions": {
    "mode_router": "context present -> LOCAL", "bm25_used": true, "rrf": true,
    "rerank_used": true, "rerank_pairs": 200, "brain_used": false,
    "self_excluded": 1, "fallback": null
  },
  "timings_ms": {"embed": 9, "faiss": 4, "bm25": 6, "rrf": 1, "rerank": 71, "brain": 0, "total": 93},
  "index_version": "arxiv2021.v3-bge-small",
  "model_version": {
    "retriever": "citerec-bge-small-ft@2026-06-20",
    "reranker": "cross-encoder/ms-marco-MiniLM-L6-v2",
    "brain": "claude-opus-4-8"
  }
}
```

| Field | Meaning |
|---|---|
| `candidates[]` | Ranked recommendations. `score` = final score (post-rerank if reranked, else RRF). `prefetch_score` = pre-rerank RRF score, kept for transparency. `reranked` = whether the cross-encoder touched this row. `reason` = rule-based (or brain-polished) one-line justification. `snippet` = verifiable abstract excerpt — the user can confirm the paper before citing. |
| `mode` | Resolved mode (`local`/`global`/`mixed`) after D1. |
| `abstained` | `true` when the abstain gate (D5) fired because no candidate cleared `τ_abstain`. When `true`, `candidates[]` carries only the nearest top-3 as "weak" suggestions (see §2.1.2). |
| `citation_sentence_stub` | Rule-based `(Author, Year)` stub over a **real** `paper_id`. Only the optional brain (D6) may *polish* phrasing — it never sources the id. |
| `decisions` | Trace of every gate's outcome (the FSM `ToolTrace`, condensed). Drives the "Why this paper?" UI panel and is the audit log. |
| `timings_ms` | Per-stage latency breakdown + `total`. `brain` is 0 when the brain is off. |
| `index_version` | Pinned index identity (corpus snapshot + encoder, §6.4). Scores are comparable **only within one `index_version`**. |
| `model_version` | Pinned retriever / reranker / brain identities. |

#### 2.1.1 Mode routing (`auto`)

`mode:"auto"` invokes decision **D1 (DETECT_MODE)** in the FSM:

- **LOCAL** if `context` is non-empty (and ≤ `τ_ctx` ≈ 60 words / 200 chars) — query = masked context + title (+ abstract); short list (K≈10). The `[CITATION]` marker is stripped/masked before embedding; its presence *confirms* LOCAL.
- **GLOBAL** if only title/abstract is supplied — query = title+abstract; reference-set list (K≈20–50).
- **MIXED** only when both a context sentence and an abstract are present. If a required signal is missing, the rule forces LOCAL or GLOBAL regardless of any brain proposal.

#### 2.1.2 Abstain behaviour

Rather than always forcing a top-k, the abstain gate (**D5 / `DecideAbstain`**) returns `abstained:true` with a `reason` and only the nearest top-3 when the best final score falls below `τ_abstain` (LOCAL 0.35, GLOBAL 0.25). This is the deployment-level mitigation for **missing-citation false confidence**: the system suggests, never auto-inserts, and an honest "no strong candidate" beats a confident wrong citation. The brain may abstain *more* conservatively but can never un-abstain below the hard floor `τ_hard=0.15`.

#### 2.1.3 Error responses

| Status | When | Body |
|---|---|---|
| `200` | normal (including `abstained:true`) | response above |
| `422` | Pydantic validation failure (e.g. both `context` and title/abstract empty, bad enum) | FastAPI validation detail |
| `503` | `/healthz` not ready: index not loaded, or **embedding dim ≠ index dim** | `{detail, healthz}` — the service refuses to serve on a dim mismatch rather than return garbage |

### 2.2 `GET /related/{paper_id}`

GLOBAL "more like this" over an existing corpus paper, using its **stored** embedding (no re-embed). Backs the discovery / lit-review job-to-be-done.

```
GET /related/arxiv:1706.03762?top_k=10&exclude_self=true
```

| Param | Default | Meaning |
|---|---|---|
| `top_k` | 10 | Neighbours to return. |
| `exclude_self` | true | Drop the paper itself and its other versions. |

Returns the same `candidates[]` schema (no `context`, so always GLOBAL). **404** if `paper_id` is absent from the corpus snapshot.

### 2.3 `GET /healthz`

Readiness probe used by Docker `HEALTHCHECK`, docker-compose, and the HF Space platform.

```jsonc
{
  "status": "ok",                       // "ok" | "degraded" | "unready"
  "index_version": "arxiv2021.v3-bge-small",
  "model_version": {"retriever": "...", "reranker": "...", "brain": "claude-opus-4-8"},
  "n_papers": 46,
  "degraded_mode": false                // true when running the numpy/sklearn fallback path
}
```

Checks, in order: index loaded → FAISS reachable → **embedding dim == index dim**. The dim check is load-critical: a 384-d encoder against a 768-d index (or vice-versa) is a silent correctness failure, so on mismatch `/healthz` returns `status:"unready"` and `/recommend` returns `503`. `degraded_mode:true` signals the offline numpy/sklearn fallback is active (no torch/faiss) — useful for confirming the Space is on the lightweight path.

### 2.4 `GET /version`

Build provenance for reproducibility and incident triage:

```jsonc
{
  "index_version": "arxiv2021.v3-bge-small",
  "model_version": {"retriever": "citerec-bge-small-ft@2026-06-20",
                    "reranker": "cross-encoder/ms-marco-MiniLM-L6-v2",
                    "brain": "claude-opus-4-8"},
  "git_sha": "…",
  "corpus_snapshot": "2021-arxiv",      // arXiv through 2021
  "build_time": "2026-06-20T…Z"
}
```

`index_version` and `model_version` are sourced from `models/model_registry.py` and are the single source of truth for "what produced this result".

---

## 3. Gradio UI

`api/ui.py` builds a Gradio Blocks app mounted on the same `:7860` process as FastAPI (so one container serves both API and UI). Two input panels map to the two modes:

- **Input A — LOCAL.** A manuscript paragraph containing a `[CITATION]` marker. Output: a ranked table (**title, authors, year, score, reason/snippet**) plus the generated citation-sentence stub.
- **Input B — GLOBAL.** Title + abstract (no marker). Output: ranked reference-list suggestions for "what should I be citing?".

**Controls:** `mode` (auto/local/global), `top_k`, `rerank` toggle, `use_brain` toggle, `exclude_self` toggle.

**Transparency & safety surfaces:**

- A **"Why this paper?"** expander renders the `decisions{}` trace and `timings_ms` for the last query — the user can see whether rerank fired, how many pairs, whether the brain was used, and how many self-cites were excluded.
- The **`use_brain` toggle is greyed out with a tooltip** when `ANTHROPIC_API_KEY` is unset, so the privacy default is visible, not hidden.
- A **privacy banner** warns that enabling the brain sends manuscript text (potentially unpublished prose) to an external API. This is the UI-level expression of risk #6 (query privacy) — brain off ⇒ retrieval/rerank are fully local, no network on the core path, no raw-context logging.

---

## 4. CLI `citerec`

`citerec/cli.py` exposes the same core for scripting and batch use. Subcommands:

```bash
# Recommend citations for a manuscript context (LOCAL/GLOBAL/auto)
citerec recommend --context "..." [--title ...] [--abstract ...] \
        --mode auto --top-k 10 --rerank/--no-rerank --brain/--no-brain --json

# GLOBAL neighbours of an existing corpus paper ("more like this")
citerec related arxiv:1706.03762 --top-k 10

# Build the dense + lexical index over the corpus
citerec index build --corpus gfissore/arxiv-abstracts-2021 --index hnsw --out ./index

# Launch FastAPI + Gradio
citerec serve --host 0.0.0.0 --port 7860
```

- `--json` emits the **exact `/recommend` response body** (same schema as §2.1) so the CLI and HTTP API are interchangeable in pipelines; without it, the CLI prints a human-readable table.
- `--brain/--no-brain` mirrors `options.use_brain`; `--brain` is a no-op without `ANTHROPIC_API_KEY`.
- `citerec index build --index hnsw|ivf|flat` selects the FAISS index type (§6.1). `--out` writes the index + corpus parquet + a `model_registry` manifest carrying `index_version`/`model_version`.
- `citerec serve` is the entrypoint baked into the Docker image (`CMD`).
- An additional `citerec train-reranker` subcommand exists for the optional CE fine-tune; it is a training/offline command, not part of the serving surface.

---

## 5. Docker, docker-compose, and Hugging Face Space

### 5.1 Dockerfile (multi-stage)

A multi-stage build keeps the runtime image small:

- **Default = CPU**, installing `faiss-cpu`. A `--build-arg CUDA=1` switches to `faiss-gpu` + a CUDA base for GPU serving (A100/L4/T4).
- The build **bakes a small demo index** — a `cs.CL` slice (the **~46-paper offline seed corpus** with its hand-set citation graph, see `data/samples.py` → `seed_corpus.jsonl`) — so the container boots and answers without downloading ~2M papers. The full corpus index is mounted/fetched at runtime via env `INDEX_URI`.
- `CMD` runs `citerec serve` → `app.py` launches **FastAPI + Gradio on `:7860`**.
- `HEALTHCHECK` curls `/healthz`.

```dockerfile
# stage 1: builder — install deps, build/copy demo index
# stage 2: runtime — slim python, faiss-cpu (or faiss-gpu via ARG CUDA), app code + demo index
ARG CUDA=0
EXPOSE 7860
HEALTHCHECK CMD curl -f http://localhost:7860/healthz || exit 1
CMD ["citerec", "serve", "--host", "0.0.0.0", "--port", "7860"]
```

### 5.2 docker-compose

`docker-compose.yml` runs the service with sensible defaults for local/dev:

- ports `7860:7860`;
- env `INDEX_URI` (point at the full index volume), `ANTHROPIC_API_KEY` (optional — unset ⇒ brain off), `CITEREC_DEVICE` (`cpu`/`cuda`);
- a named volume for the index so re-creating the container does not re-download/re-embed;
- `healthcheck` wired to `/healthz` with `depends_on: service_healthy` semantics for any companion service.

### 5.3 Hugging Face Space (Docker SDK)

The Space uses the **Docker SDK** (not the Gradio SDK) so the exact same image runs locally, in CI, and on the Space. Key behaviours:

- **Brain auto-disables when `ANTHROPIC_API_KEY` is unset.** On a public Space that is the default: the `use_brain` toggle greys out, `decisions.brain_used=false`, and the system falls back to deterministic rule-only reasons + the template `(Author, Year)` stub. No external network calls are made.
- The Space runs **entirely on the permissive path** — CC0 corpus, MIT/Apache models — so nothing research-only (scirepeval, scibert, unarXive) ships in the public artifact.
- It boots on the **baked demo index** (the ~46-paper cs.CL seed corpus) so the cold start is seconds, not a 2M-paper download. A larger index can be attached via persistent storage + `INDEX_URI`.
- If torch/faiss are absent (minimal Space hardware), the package self-selects the **numpy/sklearn degraded path** (TF-IDF dense + sklearn BM25-lite + cosine rerank), and `/healthz` reports `degraded_mode:true`.

---

## 6. Latency, scalability, and versioning

### 6.1 Latency budget (per `timings_ms`)

| Stage | Cost (GPU, hot index) | Notes |
|---|---|---|
| `embed` | ~9 ms | Encode the query with the fine-tuned bi-encoder (`bge-small`, 384-d). |
| `faiss` | ~4 ms | Dense prefetch top-N — **single-digit ms** on IVF/HNSW; the always-on hot path. |
| `bm25` | ~6 ms | Lexical prefetch (gated; cheap). |
| `rrf` | ~1 ms | Reciprocal-rank fusion, `k=60`. |
| `rerank` | ~71 ms / 200 pairs | **Dominant cost.** Gated by D4 — only runs when the top is ambiguous (`margin < 0.05` or `pool > 100`). |
| `brain` | 0 ms (off) / seconds (on) | Strictly opt-in; adds whole seconds, kept off the critical path by default. |
| `total` | ~93 ms (example) | p50/p95 `total_ms` are the headline latency SLO. |

**Levers for the latency-sensitive caller:**

- Set `options.rerank:false` for a **fast tier** that returns the RRF order directly (drops the ~70 ms reranker).
- Cap `options.prefetch_k` to bound both FAISS recall work and the number of CE pairs.
- Keep the **brain off** (default) — it is the only stage measured in seconds.
- The CE runs **batched** over the gated top-Kr (LOCAL Kr=100, GLOBAL Kr=50) rather than the full pool.

### 6.2 The hot path stays cheap by design

The architecture deliberately puts the expensive components behind gates:

- **FAISS prefetch is always on and single-digit-ms** — it carries every request.
- **BM25 and the cross-encoder are gated** (coverage gate D3, rerank gate D4) so they only run when they add value.
- **The brain is off the critical path** — opt-in, never on the default served route.

### 6.3 Scalability

- **Index sharding** by category/year gives horizontal scale and lets `options.categories` / `min_year`/`max_year` queries hit only the relevant shards; results are merged across shards via **RRF**.
- **FAISS index type** tunes the RAM/recall/latency trade for ~2M vectors: `IVFFlat`/`IVFPQ` (tune `nprobe`; **PQ keeps RAM modest**) or **HNSW** for the lowest-latency reads. Selected at build time via `citerec index build --index ivf|hnsw|flat`.
- The reranker (the dominant cost) scales by **capping `prefetch_k`**, **batching pairs**, and exposing the **`rerank:false` fast tier**.

### 6.4 Model & index versioning

- **`index_version`** (e.g. `arxiv2021.v3-bge-small`) and **`model_version{retriever,reranker,brain}`** are **pinned** and returned on every `/recommend`, `/healthz`, and `/version` response, sourced from `models/model_registry.py`.
- **Scores are comparable only within a single `index_version`** — a re-embed with a different encoder produces a different geometry.
- **Blue/green re-embed:** build a new index under a **new** `index_version`, validate **Recall@K** on the held-out eval set (scidocs / unarXive_citrec edges), then **atomically flip** traffic. The old index stays warm for instant rollback.
- **`/healthz` blocks a dim mismatch** (embedding dim ≠ index dim) so a half-flipped or misconfigured deploy fails closed rather than serving incoherent results.

---

## 7. Deployment challenges & limitations

| # | Challenge / limitation | Deployment-level handling |
|---|---|---|
| 1 | **Dim-mismatch correctness trap** — a 384-d (`bge-small`) encoder cannot read a 768-d (`scincl`/`specter2`/`bge-base`) index. | `/healthz` asserts `embedding dim == index dim` and fails closed (`503`); blue/green re-embed bumps `index_version` so old and new vectors are never mixed. |
| 2 | **Cross-encoder latency** dominates the budget (~70 ms / 200 pairs) and is GPU-hungry on CPU-only Spaces. | CE is **gated** (D4), runs batched over top-Kr only, exposes a `rerank:false` fast tier, and degrades to sklearn-cosine rerank on the CPU path. |
| 3 | **Corpus recency & coverage** — `gfissore/arxiv-abstracts-2021` ends **2021** and is **arXiv-only** (no post-2021, no non-arXiv venues/books). | `/version` + `/healthz` surface `corpus_snapshot`/`index_version`; the UI shows a "corpus = arXiv through 2021" banner; the system never claims exhaustiveness; blue/green re-embed refreshes the snapshot. |
| 4 | **No citation edges in the served corpus.** `arxiv-abstracts-2021` is pure metadata (no links) — it is only the candidate pool. | Citation supervision lives in training data (scirepeval cite_prediction GLOBAL, unarXive_citrec LOCAL), which is **research-only and never shipped**; the serving image carries only the CC0 corpus + permissive models. |
| 5 | **Query privacy** — LOCAL `context` is unpublished manuscript prose. | Brain **opt-in, OFF by default**; core retrieval/rerank fully local (no network); UI privacy banner + per-request consent; **no raw-context logging when brain off**; brain auto-disabled without a key (the default on a public Space). |
| 6 | **Cold start at 2M papers.** Loading the full FAISS index is slow and memory-heavy. | Docker image **bakes a ~46-paper cs.CL demo index** so the Space boots in seconds; full index mounted/fetched via `INDEX_URI`; IVFPQ keeps RAM modest. |
| 7 | **Heavy-dependency fragility.** torch/faiss/transformers may be unavailable or wrong-versioned on minimal hardware. | All heavy deps **lazy-imported**; the package runs end-to-end on numpy/pandas/sklearn (`degraded_mode:true`) so the service never hard-fails on a missing GPU lib. |
| 8 | **False confidence on missing citations** — a ranker always returns *something*. | **Abstain gate** (D5, `τ_abstain` LOCAL 0.35 / GLOBAL 0.25) returns `abstained:true` + nearest top-3 instead of a forced top-k; every candidate carries a verifiable `paper_id` + `snippet`; the system **suggests, never auto-inserts**. |
| 9 | **Self-citation / popularity gaming** at serve time. | `exclude_self` **on by default** (id / near-dup title / same arXiv-base version); self-recommendation rate logged; outputs treated as suggestions (rate-limit, no raw internal scores exposed). |
| 10 | **Brain hallucination** — an LLM can fabricate or misattribute a citation sentence. | The `citation_sentence_stub` is **rule-based over a real `paper_id`**; the brain may only *polish* phrasing (never source an id) and its text is labelled "draft — verify". |

---

## 8. Summary

P09 deploys as one FastAPI process (`POST /recommend`, `GET /related/{id}`, `/healthz`, `/version`) with a co-mounted Gradio UI and a `citerec` CLI, packaged via multi-stage Docker / docker-compose / a Docker-SDK Hugging Face Space. The served path is **license-clean** (CC0 corpus + MIT/Apache models), **privacy-preserving** (brain off by default, local core), and **fast** (single-digit-ms FAISS hot path, gated cross-encoder, brain off the critical path). Correctness and operability are guarded by **pinned `index_version`/`model_version`**, a **dim-mismatch `/healthz` gate**, **blue/green re-embed**, and an **abstain gate** that keeps the system honest about what it does and does not know.
