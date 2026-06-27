# Deploying to a Hugging Face Space (Docker SDK)

The Citation Recommendation system ships as a single Docker image serving the
FastAPI REST API **and** the Gradio UI (mounted at `/ui`) on port `7860`.

## 1. Create the Space

1. New Space → **SDK: Docker** → name e.g. `citerec`.
2. Push this repo to the Space (or point it at your GitHub repo).
3. The Space builds the root `Dockerfile` automatically and runs
   `uvicorn citerec.api.app_combined:app --host 0.0.0.0 --port 7860`.

## 2. Files the Space needs (already in this repo)

```
Dockerfile                 # CPU image: bge-small + FAISS run on CPU
src/citerec/...            # the package (installed with .[ml,api,report])
configs/infer.yaml         # serving config
sample_data/               # offline seed corpus so the Space boots with zero network
```

## 3. Secrets (optional)

| Secret | Effect |
|---|---|
| `CITEREC_LLM_API_KEY` | Enables the optional LLM citation-reasoning brain. **Unset → the brain auto-disables** and the system runs fully on deterministic rules (recommended default for privacy). |

Set it under **Settings → Variables and secrets** if you want the brain. The
Space works fully without it.

## 4. First boot

On first request the Space pulls `BAAI/bge-small-en-v1.5` +
`cross-encoder/ms-marco-MiniLM-L6-v2` from the Hub and builds the prefetch index
over a corpus slice (configurable via `configs/infer.yaml` `corpus_limit`). To
boot instantly without any download it falls back to the bundled
`sample_data/seed_corpus.jsonl` (46 papers + citation graph).

To serve the full arXiv corpus, mount/download a prebuilt index and set
`CITEREC_INDEX_DIR` / `CITEREC_ARTIFACTS_DIR`.

## 5. Endpoints

- `GET  /ui` — the Gradio app (paste a paragraph with `[CITATION]`, or a paper).
- `POST /recommend` — JSON API (see `docs/deployment.md`).
- `GET  /related/{paper_id}` — "more like this".
- `GET  /healthz` · `GET /version`.

## 6. Resource notes

- CPU is enough for bge-small + a ≤100k-paper FAISS index. For the full ~2M arXiv
  corpus use an upgraded Space (more RAM) or an IVF/HNSW index with PQ compression.
- The cross-encoder reranker is gated (D4) so most requests skip it; allow
  `options.rerank=false` for a fast prefetch-only tier.
