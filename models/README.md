# Models directory

Trained model checkpoints and the prefetch index live here at runtime. **Large
artifacts are git-ignored** (see `.gitignore`) — only this README is committed.

## What lands here after training / indexing

```
models/
├── retriever/                      # fine-tuned context→cited-paper bi-encoder
│   ├── final/                      #   SentenceTransformer.save_pretrained(...)
│   │   ├── config.json, model.safetensors, tokenizer.*, modules.json
│   │   └── model_meta.json         #   {"version": "...", "base_model": "..."}
│   └── checkpoint-*/               #   intermediate HF checkpoints (resume-safe)
├── reranker/                       # optional fine-tuned cross-encoder
│   └── final/
└── index/                          # prefetch index over the candidate corpus
    ├── papers.faiss / embeddings.npz   # dense vectors (FAISS or numpy fallback)
    ├── bm25.pkl                        # BM25 keyword index
    ├── meta.parquet                    # id,title,abstract,authors,fields,year
    └── id_map.json                     # row ↔ paper-id map + index_version
```

## How to populate it

| Path | Produced by |
|---|---|
| `retriever/` | `citerec train-retriever` (or the Colab notebook autopilot) |
| `reranker/`  | `citerec train-reranker` (optional second stage) |
| `index/`     | `citerec build-index` (encodes the corpus + builds FAISS/BM25) |

Paths are configurable via the `CITEREC_MODEL_DIR` / `CITEREC_INDEX_DIR`
environment variables (defaults under `CITEREC_ARTIFACTS_DIR`). Nothing is
hard-coded — see `src/citerec/config.py`.

If no fine-tuned model is present, the system **degrades gracefully**: the
bi-encoder falls back to the base `BAAI/bge-small-en-v1.5`, and if
`sentence-transformers`/`torch` are unavailable it falls back to a TF-IDF
retriever, so prefetch still runs offline.
