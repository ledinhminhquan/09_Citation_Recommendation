# ☁️ Colab Training Guide — Citation Recommendation

Fine-tune the **context→cited-paper bi-encoder** (and optionally a cross-encoder
**reranker**) on Colab (Pro/Pro+), then test recommendations and collect the
deliverables. The notebook auto-adapts to **H100 / A100 / L4 / T4** and **resumes**
after a disconnect.

---

## 0. What you need
- Google **Colab** (Pro+ for H100/A100; T4/L4 also work — bigger GPU = bigger batch = more in-batch negatives).
- (Recommended) a **public GitHub repo** with this project, or upload the folder to Drive.
- A Hugging Face account (the corpus + citation datasets + base models are public; a token only speeds up downloads).

## 1. Get the project onto Colab
- **Option A (GitHub):** push this folder to `https://github.com/<you>/citerec`, set `GIT_REPO_URL` in cell 0.
- **Option B (Drive):** upload `09_Citation_Recommendation/` to `MyDrive/citerec/citerec/`.

## 2. Drive layout (artifacts persist here → training survives disconnects)
Auto-created by the notebook under `MyDrive/citerec/artifacts/`:
```
artifacts/
├── models/
│   ├── retriever/<version>/   # fine-tuned context→cited bi-encoder (+ latest pointer)
│   └── reranker/<version>/    # optional fine-tuned cross-encoder
├── index/        # (optional) cached FAISS prefetch index
├── runs/         # eval / error-analysis / benchmark / monitoring JSON
├── submission/   # report.pdf + slides.pptx + submission_bundle.zip
└── hf_cache/     # HuggingFace model + dataset cache
```

## 3. Configure & run
1. Open `notebooks/Citation_Recommendation_Colab_Training_H100_AUTOPILOT.ipynb` in Colab.
2. `Runtime → Change runtime type → GPU` (H100 if available).
3. **Cell 0 (Controls):**
   - `GIT_REPO_URL` (or use Drive),
   - `BASE_MODEL` — `BAAI/bge-small-en-v1.5` (fast, 384-d, default) or `malteos/scincl` (768-d, citation-graph pretrained, strongest),
   - `CITE_CONFIG` — `cite_prediction` (676K, fast) or `cite_prediction_new` (6.2M, strongest) on an H100,
   - `MAX_TRAIN_TRIPLETS`, `EPOCHS`, `CORPUS_LIMIT`, `TRAIN_RERANKER`.
4. `Runtime → Run all` → installs Colab-safe deps (never touches torch), auto-profiles the GPU
   (batch size = #in-batch negatives, bf16/fp16, CachedMNRL on T4), then runs **autopilot** (cell 9):
   train retriever → train reranker → evaluate → analysis → `report.pdf` + `slides.pptx` + grade + bundle.
5. **Disconnected?** Re-run **cell 9** — it resumes from the last checkpoint on Drive.

## 4. Verify it worked
- **Cell 10c / 11** — `evaluate` should show the fine-tuned retriever **beating BM25 and the
  zero-shot base** on **Recall@10 / MRR** (clearest on the real arXiv corpus + scirepeval edges;
  metrics saturate on a tiny corpus).
- **Cell 12** — `recommend` returns relevant papers to cite for a LOCAL context and a GLOBAL paper,
  with the 5 agent decisions (D1–D5) in the trace.
- **Cell 13** — find `report.pdf` + `slides.pptx` + `submission_bundle.zip` in `…/submission/`.

## 5. Use the model later
```python
from sentence_transformers import SentenceTransformer
m = SentenceTransformer(".../models/retriever/latest")
emb = m.encode(["We retrieve passages with a dual-encoder dense retriever [CIT]."],
               normalize_embeddings=True)
# cosine-search emb against your indexed paper embeddings (the prefetch stage)
```
or simply: `citerec recommend --context "..."` / `citerec serve --ui`.

## Troubleshooting
- **OOM** → lower `per_device_train_batch_size` (the GPU profile sets it) or `CORPUS_LIMIT`; on T4 the
  profile auto-switches to `CachedMultipleNegativesRankingLoss` to keep a big negative pool in low VRAM.
- **`cite_prediction_new` is 14 GB** → use `cite_prediction` (1.5 GB) unless you're on an H100 with time.
- **Metrics saturate** on a small corpus — raise `CORPUS_LIMIT` so BM25 / zero-shot / fine-tuned differ.
- **`scirepeval` license** is research-only (ODC-BY) — keep the trained model for research/coursework; the
  base models (bge MIT / scincl MIT / ms-marco Apache) and the arXiv corpus (CC0) are permissive.
- **No `sentence-transformers`** → the engine falls back to TF-IDF + BM25 (still runs, lower quality).
