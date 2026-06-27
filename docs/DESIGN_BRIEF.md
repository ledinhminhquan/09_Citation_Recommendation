# P09 — Citation Recommendation System — Design Brief

> NLP-in-Industry final assignment, project P09. Reference: SciLit (ACL 2023 demo, [arXiv:2306.03535](https://arxiv.org/abs/2306.03535), [repo](https://github.com/nianlonggu/SciLit)) + Local Citation Recommendation w/ HAtten (ECIR 2022, [arXiv:2112.01206](https://arxiv.org/abs/2112.01206), [repo](https://github.com/nianlonggu/Local-Citation-Recommendation)) + Reranking-for-improving-citation-recommendation.
> Reuses the P08 "scisearch" stack (bi-encoder + FAISS + BM25 + RRF + cross-encoder reranker + agentic FSM). New trainable angle: a **context → cited-paper** bi-encoder supervised by the **real citation edge**, optionally + a **(context, candidate)** cross-encoder reranker — exactly SciLit's Prefetch+Rerank design.
> Target: H100 Colab Pro+ auto-adapting to A100/L4/T4. HF Pro account `ledinhminhquan`. All ids verified on the HF Hub on 2026-06-26 unless flagged.

---

## 1. Problem & business value

**What it does.** Given (a) a **citation context** — a sentence/passage in a manuscript where a citation marker belongs (optionally + the citing paper's title/abstract), or (b) a **whole query paper** — recommend papers to **cite** from a large corpus.

**Two modes (one trained encoder, different pooling of the same citation edges):**
- **LOCAL** — anchor = a single citation-context sentence/window (the text around the marker, with the cited-paper info masked), optionally + citing title/abstract → the **specific cited paper** (usually single ground-truth).
- **GLOBAL** — anchor = the whole query paper (title + abstract, or pooled chunks), no context sentence → the **set of papers it should cite** (multi-relevant).

**Users & jobs-to-be-done.**

| User | Job-to-be-done | Mode |
|---|---|---|
| Author drafting a manuscript | "I wrote a claim — suggest the citation that belongs here." (writing-assistant) | LOCAL |
| Researcher doing related-work | "Given my abstract, what should I be citing that I missed?" (missing-related-work) | GLOBAL |
| Reviewer / editor | "Is this paper's reference list complete? What obvious citations are absent?" (citation-completeness check) | GLOBAL |
| Lit-review / discovery tool | "More papers like this one" (paper → neighbors) | GLOBAL (`/related`) |
| Cite-need gate (optional) | "Does this sentence even need a citation before I recommend?" | LOCAL pre-filter |

**Success metrics.**

| Type | Metric | Target / definition |
|---|---|---|
| Business | Suggestion acceptance rate | % of recommended citations a user keeps/inserts (proxy: top-1 / top-5 click-through) |
| Business | Time-to-find-citation | median seconds from query to accepted citation vs manual search baseline |
| Business | Coverage of recall | % of a paper's true references surfaced in top-K (completeness check) |
| Business | Trust / abstention quality | % of "no confident citation" responses that were correct to abstain (no false confidence) |
| Technical | Recall@K (= Hits@K) | K ∈ {5,10,20,50,100,200,500,1000,2000}; **headline** metric (SciLit/Gu et al.) |
| Technical | MRR | mean reciprocal rank of the first/only cited paper; second headline metric |
| Technical | MAP@K | GLOBAL multi-relevant ordering quality |
| Technical | nDCG@K | graded/position-aware (co-citation weighting) |
| Technical | Latency | p50/p95 `total_ms`; prefetch single-digit ms, gated rerank ~70 ms/200 pairs (GPU) |

**Contribution to demonstrate:** fine-tuning the bi-encoder on **real citation edges** (context → cited paper) beats zero-shot SPECTER2/SciNCL/bge, and adding the cross-encoder reranker lifts it further (SciLit's central claim: e.g. Recall@10 ~0.28 prefetch-only → ~0.45 reranked).

---

## 2. VERIFIED stack table

All ids checked via `hub_repo_details` on 2026-06-26 under user `ledinhminhquan`. **Load-critical:** the FAISS index dim must equal the encoder output dim — you cannot mix 384-d and 768-d vectors in one index.

### Datasets

| id | role | VERIFIED | License | Size / schema |
|---|---|---|---|---|
| `gfissore/arxiv-abstracts-2021` | **CORPUS (candidate pool) + offline-fallback base + GLOBAL eval** | VERIFIED | **CC0-1.0** | ~2.0M papers; cols `id, submitter, authors, title, comments, journal-ref, doi, abstract, report-no, categories[], versions[]`. **NO citation edges** — pure metadata. |
| `allenai/scirepeval` cfg `cite_prediction` | **CITATION SUPERVISION — GLOBAL train (PRIMARY, smoke/standard)** | VERIFIED | ODC-BY (benchmark-level; S2ORC/S2AG terms) → **flag research-only for redistribution** | train 676.1K / val 143.7K triplets; cols `query`/`pos`/`neg`, each struct `{doc_id, title, abstract, sha, corpus_id}` (`neg` is a pre-mined hard negative) |
| `allenai/scirepeval` cfg `cite_prediction_new` | CITATION SUPERVISION — GLOBAL train (SCALE) | VERIFIED | ODC-BY | train **6.2M** / val 176.4K graded triplets (~14.3 GB); `neg.score` ∈ {-1,0,1} hard-negative grade |
| `allenai/scirepeval` cfg `cite_prediction_aug2023refresh` | GLOBAL train (refresh variant) | VERIFIED | ODC-BY | train 475.7K, same triplet schema |
| `saier/unarXive_citrec` | **CITATION SUPERVISION — LOCAL train+eval (PRIMARY for local mode)** | VERIFIED | **CC-BY-SA-4.0** | train 1.9M / val 225.3K / test 225.1K paragraphs; cols `_id, text (context paragraph), marker, marker_offsets, label (OpenAlex id of cited paper)`. CS-only; markers normalized; **target is only an OpenAlex id → hydrate title+abstract via OpenAlex API/join** |
| `sentence-transformers/specter` cfg `triplet` | GLOBAL train (drop-in ST triplets) | VERIFIED | **UNVERIFIED-LICENSE** (no card tag; SPECTER/SciDocs-derived) | 684.1K triplets (anchor/positive/negative = titles); fast smoke-test path |
| `allenai/scirepeval` cfg `scidocs_view_cite_read` | EVAL (cite/coview/coread proximity, GLOBAL) | VERIFIED | ODC-BY | eval 142.0K, 8 cols; preview schema before relying on it |
| `BeIR/scidocs` (+ `BeIR/scidocs-qrels`) | **EVAL — retrieval (GLOBAL, BEIR Citation-Prediction)** | VERIFIED | **CC-BY-SA-4.0** | corpus 25.7K (`_id,title,text`), queries 1.0K (`_id,title,text`), qrels = cite relevance |
| `mteb/scidocs-reranking` | EVAL — rerank (GLOBAL) | VERIFIED | (no tag; SciDocs/BeIR-derived, CC-BY-SA) | test 4.0K / val 4.0K; `query` (title), `positive[]`, `negative[]` (titles) |
| `allenai/scirepeval` cfg `high_influence_cite` | EVAL/train — influential-cite (secondary) | VERIFIED | ODC-BY | train 58.6K / val 7.4K / eval 1.2K |

### Avoid as primary (do not use as the recommendation label)

| id | Why excluded | Note |
|---|---|---|
| `allenai/scicite` | citation-**intent** classification (method/background/result), **not** recommendation | license `unknown`; at most auxiliary signal |
| `copenlu/citeworth` | citation-**detection** (is sentence cite-worthy?), **not** recommendation | **CC-BY-NC-4.0 → research-only**; usable only for the optional cite-need gate, never in a commercial path |
| ACL-ARC | citation-intent; not a permissive standalone HF dataset (Semantic Scholar terms) | not a retrieval target |
| `ragrawal36/etd-s2orc-citations-*-hard-neg-sft` | **UNVERIFIED — broken parquet, no card, no license** | do NOT use |
| `allenai/specter`, `allenai/specter2`, `allenai/specter_triplets`, `saier/unarXive-2024` | **not found on Hub** as datasets | SPECTER triplets live only at `sentence-transformers/specter`; SPECTER2 is a *model* |
| ACL-200 / RefSeer / arXiv(CitationRec) / FullTextPeerRead | the canonical LOCAL benchmarks, **UNVERIFIED on HF Hub** | distributed via the nianlonggu GitHub repos (download scripts) with schema `{citing_title, citing_abstract, local_context}`; fetch there as research-use |

### Models

| Role | id | VERIFIED | License | Params / dim | Note |
|---|---|---|---|---|---|
| Bi-encoder **PRIMARY (lightweight default / P08 carry-over)** | `BAAI/bge-small-en-v1.5` | VERIFIED | **MIT** | 33.4M / **384-d** | fastest FAISS index; default trainable base |
| Bi-encoder **DOMAIN PRIMARY (best citation prior)** | `malteos/scincl` | VERIFIED | **MIT** | 109.9M / **768-d** | SciNCL; citation-neighbourhood contrastive on S2ORC; single-file `sentence-transformers`, trivial to fine-tune; **best citation-graph prior** |
| Bi-encoder DOMAIN alt / ensemble | `allenai/specter2_base` (+ `allenai/specter2` proximity adapter) | VERIFIED | **Apache-2.0** | bert-base / **768-d** | CLS pooling; needs `adapters` lib; proximity adapter = link-prediction/citation geometry; `specter2_adhoc_query` adapter for short-query LOCAL mode |
| Bi-encoder 768-d fallback (index-matches SciNCL) | `BAAI/bge-base-en-v1.5` | VERIFIED | **MIT** | 109.5M / **768-d** | hot-swap with SciNCL/SPECTER2 without re-dimensioning |
| Reranker **PRIMARY** | `cross-encoder/ms-marco-MiniLM-L6-v2` | VERIFIED | **Apache-2.0** | 22.7M | canonical id `…-L6-v2` (memo's `-L-6-v2` redirects here); tiny/fast; P08 default |
| Reranker base / domain (SciLit's actual reranker) | `allenai/scibert_scivocab_uncased` | VERIFIED | **NO LICENSE TAG → research-only until confirmed** | bert-base / 768-d | raw MLM; needs fine-tuning; SciLit/HAtten's reranker base |
| Reranker stronger (L4/A100) | `BAAI/bge-reranker-base` | VERIFIED | **MIT** | 278.0M | XLM-RoBERTa CE |
| Reranker max-quality (A100/H100 only) | `BAAI/bge-reranker-v2-m3` | VERIFIED | **Apache-2.0** | 567.8M | multilingual, heavy |
| **Brain (optional LLM)** | `claude-opus-4-8` | — | Anthropic API | — | opt-in, **OFF by default** (privacy) |

> **Disambiguation:** Where sections differed on the trainable base — bge-small (lightweight, 384-d, MIT) vs SciNCL (citation-graph prior, 768-d, MIT) — both are license-clean MIT. **Default to `bge-small` for the smallest index and the T4 path; use `malteos/scincl` as the domain-primary** when a 768-d index is affordable (its citation-graph pretraining is the closest prior to the supervision signal). SPECTER2-proximity (Apache) is the strong cross-check/ensemble member. `scibert_scivocab_uncased` has **no license tag** — prefer SciNCL/SPECTER2 for any redistributable domain-encoder path.

> **No `nianlonggu/*` checkpoints exist on the HF Hub** (`https://huggingface.co/nianlonggu` → 404). SciLit / Local-Citation-Recommendation distribute weights via custom download scripts (their server / Google Drive). **Never hardcode any `nianlonggu/...` HF id in Colab — it will 404.** Reproduce the Prefetch+Rerank design with the models above, or fetch SciLit weights via the GitHub scripts.

### Libraries
`sentence-transformers` (v3+, Trainer API), `transformers`, `adapters` (only for SPECTER2 adapter path), `faiss-cpu`/`faiss-gpu`, `rank_bm25`, `datasets`, `anthropic` (brain), `fastapi`+`uvicorn`, `gradio`, `numpy`/`pandas`/`scikit-learn` (mandatory fallback path). **All heavy deps lazy-imported** so the package imports and runs with only numpy/pandas/sklearn.

---

## 3. System pipeline

```
                          P09 CiteAgent — Prefetch+Rerank (SciLit-style)

  raw query (manuscript passage w/ [CITATION] marker, and/or title+abstract, already_cited_ids)
        │
        ▼
  ┌─────────────────────┐  S0 PARSE_CONTEXT
  │ parse + normalize   │  strip/mask marker → CIT token; trim local_context (~200 chars);
  │ mask CIT            │  emit Query{citing_title?, citing_abstract?, local_context?, marker_span?, already_cited_ids}
  └─────────┬───────────┘
            ▼
  ┌─────────────────────┐  S1 DETECT_MODE  (D1)
  │ mode router         │  local_context present & short → LOCAL ; only title/abstract → GLOBAL ; both → MIXED
  └─────────┬───────────┘  build query_text per mode
            ▼
  ┌─────────────────────────────── S2 PREFETCH ───────────────────────────────┐
  │   dense (FAISS / bge|scincl)            BM25 (rank_bm25)                    │
  │            └──────────────┐      ┌──────────────┘                          │
  │                        RRF fuse (k=60)  → top-N pool   meta{overlap_frac}   │
  └─────────┬─────────────────────────────────────────────────────────────────┘
            ▼
  ┌─────────────────────┐  S3 FILTER_KNOWN  (D2)
  │ self/dup/known       │  drop self-cite (id / title≈0.95+author overlap / same arXiv-base version);
  │ filter               │  drop already_cited (unless GLOBAL & show_existing); dedup by (title,authors)
  └─────────┬───────────┘
            ▼
  ┌─────────────────────┐  S4 COVERAGE_GATE  (D3)   ── low? ──► WIDEN (N↑, query-expand, re-fuse)
  │ coverage gate       │      cov = f(rrf_top1, pool_size, overlap_frac)        │ loop ≤ max_widen=2
  └─────────┬───────────┘  ◄──────────────────────────────────────────────────────┘
            ▼
  ┌─────────────────────┐  S5 RERANK_GATE  (D4)  ── ambiguous (margin<τ / pool>K_big)? ──►
  │ gated cross-encoder │      run CE on top-Kr (LOCAL Kr=100, GLOBAL Kr=50)  ; else keep RRF order
  └─────────┬───────────┘
            ▼
  ┌─────────────────────┐  S6 DECIDE_ABSTAIN  (D5)  ── best < τ_abstain ? ──► ABSTAIN {nearest top3}
  │ confidence/abstain  │
  └─────────┬───────────┘
            ▼
  ┌─────────────────────┐  S7 PRESENT  (+ optional D6 generation gate)
  │ present + cite stub │  ranked recommendations[] + rule-based "(Author, Year)" stub
  │                     │  (+ optional T5/LLM citation-sentence when generate=on & confident)
  └─────────┬───────────┘
            ▼
   {mode, recommendations[], scores, abstained?, citation_sentence_stub, trace}
```

---

## 4. Trainable model plan

### 4.0 What we train (and why supervision is stronger than P08)
The trainable core is a **context → cited-paper bi-encoder** (the SciLit/HAtten "prefetcher"), optionally + a **(context, candidate) cross-encoder reranker**. Unlike P08's *synthetic* title→abstract pairs, here the **citation edge itself is the gold label**: the positive is the paper actually cited. One trained encoder serves both modes (LOCAL = sentence anchor; GLOBAL = paper anchor — different pooling of the same edges). Design source (verified from `Local-Citation-Recommendation` README): query = local context + citing title + abstract; positive = cited title+abstract; hard negatives = prefetched top-K minus gold; iterative *train → re-embed → re-prefetch* loop; SciBERT reranker trained on triplets from the prefetcher's **top-2000**.

### 4.1 Pair / triplet construction

**Anchor text (one encoder, both modes):**
```
LOCAL  anchor = "[CONTEXT] {left_context} {right_context} [TITLE] {citing_title} [ABS] {citing_abstract}"
GLOBAL anchor = "[TITLE] {citing_title} [ABS] {citing_abstract}"
```
Mask the marker (`[1]`/`(Smith, 2019)` → `[CIT]`/`[MASK]`) so the model can't cheat off it (HAtten keeps **200 chars around the marker**). **Positive doc text:** `"[TITLE] {cited_title} [ABS] {cited_abstract}"` (abstract truncated ~250 words). Use the **same section-tag prefix scheme** for queries and docs.

**Positive sources (mix three streams):**
1. **Real citation pairs — `allenai/scirepeval` cfg `cite_prediction`** (676K; or `cite_prediction_new` 6.2M for scale). Drop straight into MNRL as `(anchor=query, positive=pos, negative=neg)` — zero preprocessing; this is paper→paper (GLOBAL-style) supervision with a pre-mined hard negative. Smoke-test path: `sentence-transformers/specter` `triplet` config (anchor/positive/negative, drop-in).
2. **Real LOCAL pairs — `saier/unarXive_citrec`** (CC-BY-SA-4.0): `(context paragraph → cited paper)`. Hydrate the OpenAlex `label` id → title+abstract via OpenAlex API or join to corpus. CS-only; markers normalized. This is the **only verified permissive HF source of true (context → cited) pairs**.
3. **Mined / synthetic weak positives — `gfissore/arxiv-abstracts-2021`** (CC0): build the searchable index AND mine weak positives where coverage is thin (same fine-grained category + high embedding similarity = co-citation-like). For LOCAL pairs anchored to the **arxiv corpus** specifically (no permissive ready-made set covers arxiv broadly), **synthesize**: take a citing abstract's sentence most similar (BM25/embedding) to a real scirepeval cited neighbor, mask the marker, use the cited paper as pseudo-positive. **Clearly label synthetic / lower-weight / warm-up only**; evaluate on real `unarXive_citrec`/`scidocs`. Mirrors P08's synthetic-pairs honesty.

**Hard negatives (the key ingredient, SciLit-style):**
- **Round 0:** the `neg` already in `cite_prediction` + BM25 top-K over the corpus **minus the gold** (lexically close, semantically wrong).
- **Round 1+ (iterative refresh):** after epoch 1, re-embed corpus with the current checkpoint, prefetch top-K (K≈50–100) per anchor, **remove gold and any other true citations of the anchor** (false-negative guard — co-citations are the dangerous case), sample the rest. Biggest quality jump (HAtten's train→re-embed→re-prefetch loop).
- With **MNRL**: rely on in-batch negatives (every other positive is a negative) + **1 explicit mined hard negative per anchor**. Keep batches large. Use `BatchSamplers.NO_DUPLICATES` so a true positive never appears as another row's in-batch negative.

**Dataset object:** `datasets.Dataset` with columns `["anchor","positive","negative"]` (triplet) or `["anchor","positive"]` (pairs; in-batch negatives only). **Split by citing-paper, not by edge** — no paper in val may appear in any train pair.

### 4.2 Bi-encoder `SentenceTransformerTrainer` config (ST v3+)

```python
from sentence_transformers import (
    SentenceTransformer, SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.losses import MultipleNegativesRankingLoss          # CachedMNRL for low VRAM
from sentence_transformers.training_args import BatchSamplers
from sentence_transformers.evaluation import InformationRetrievalEvaluator

model = SentenceTransformer("BAAI/bge-small-en-v1.5")   # VERIFIED MIT, 384d; or malteos/scincl / specter2_base (768d)
loss  = MultipleNegativesRankingLoss(model, scale=20.0, similarity_fct="cos_sim")

args = SentenceTransformerTrainingArguments(
    output_dir="p09-citerec-biencoder-bge-small",
    # ---- schedule ----
    num_train_epochs=2,                       # 1–3; 2 = sweet spot for ~0.7M+ triplets
    learning_rate=2e-5,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    weight_decay=0.01,
    max_grad_norm=1.0,
    # ---- batch / in-batch negatives (THE knob for MNRL) ----
    per_device_train_batch_size=128,          # see GPU table; bigger = more in-batch negatives = better
    per_device_eval_batch_size=256,
    gradient_accumulation_steps=1,            # grad-accum does NOT add in-batch negatives; use CachedMNRL instead
    # ---- precision ----
    bf16=True,                                # H100/A100/L4 (Ampere+); set fp16=True on T4
    tf32=True,                                # H100/A100 matmul speedup; harmless elsewhere
    # ---- the MNRL-critical sampler ----
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    # ---- eval / checkpointing ----
    eval_strategy="steps", eval_steps=500,
    save_strategy="steps", save_steps=500, save_total_limit=2,
    logging_steps=100,
    load_best_model_at_end=True,
    metric_for_best_model="eval_citerec-val_cosine_ndcg@10",   # see GOTCHA
    greater_is_better=True,
    dataloader_num_workers=4, seed=42,
)

ir_eval = InformationRetrievalEvaluator(
    queries=val_queries, corpus=val_corpus, relevant_docs=val_qrels,
    name="citerec-val",                        # -> metric keys like "citerec-val_cosine_ndcg@10"
    map_at_k=[10], ndcg_at_k=[10],
    accuracy_at_k=[1, 5, 10], precision_recall_at_k=[5, 10, 20, 50],
    mrr_at_k=[10], show_progress_bar=True, corpus_chunk_size=50000,
)

trainer = SentenceTransformerTrainer(
    model=model, args=args,
    train_dataset=train_ds,         # columns: anchor, positive, negative
    eval_dataset=val_ds, loss=loss, evaluator=ir_eval,
)
trainer.train()
```

> **Metric-key GOTCHA (do not skip).** `metric_for_best_model` must equal `eval_` + evaluator `name=` + `_` + metric, i.e. `eval_citerec-val_cosine_ndcg@10`. Writing `"ndcg@10"` silently breaks `load_best_model_at_end` (`KeyError`). Log one eval step and copy the exact printed key. **Select by an IR metric (nDCG@10/Recall@K/MRR), never `eval_loss`** — MNRL loss keeps dropping while retrieval quality plateaus/overfits.

> **Low-VRAM note.** With MNRL, batch size *is* the negative count, and `gradient_accumulation_steps` does NOT increase in-batch negatives. To get a large negative pool on small GPUs, swap to `CachedMultipleNegativesRankingLoss` with `mini_batch_size=16–32` (GradCache simulates 256–512 while only the mini-batch is in memory). This is the T4/L4 path.

### 4.3 Anti-overfitting checklist
- **Scale + diversity beat epochs** — ≥0.5–1M triplets across many arXiv categories; don't over-epoch a small slice.
- **1–2 epochs** bi-encoder, **1** reranker; watch the IR metric for the early peak.
- **`BatchSamplers.NO_DUPLICATES`** — mandatory with MNRL.
- **Dedup hard**, no train/val leakage at the **paper** level (split by citing-paper, not edge).
- **False-negative scrub** when mining hard negatives (exclude actual citations of the anchor; co-citations are the classic trap).
- **Evaluate by IR metric, not loss**; `load_best_model_at_end` on that metric.
- **Mild positive truncation** (~250 words) to stop memorizing abstract tails.
- **Validate cross-domain** (hold out a few categories entirely).

### 4.4 GPU-profile table
For MNRL, effective batch = in-batch negative count. Favor the largest real per-device batch; fall to CachedMNRL only when memory forces it. Times for the 676K `cite_prediction` set, bge-small (33M, 384d), seq 256, ~2 epochs.

| GPU (VRAM) | Loss / strategy | `train_batch_size` | grad-accum | Precision | Effective neg pool | Throughput | ~Time/2ep |
|---|---|---|---|---|---|---|---|
| **H100 80GB** | MNRL | **256** (try 384) | 1 | bf16+tf32 | ~256–384 | ~3.5–4.5k ex/s | **~10–15 min** |
| **A100 40/80GB** | MNRL | **128** (160 on 80GB) | 1 | bf16+tf32 | ~128–160 | ~2–3k ex/s | ~20–30 min |
| **L4 24GB** | MNRL (or CachedMNRL) | **64** | 1 (or 2) | bf16 | ~64 (more via Cached) | ~0.8–1.2k ex/s | ~45–70 min |
| **T4 16GB** | **CachedMNRL** `mini_batch_size=16` | **32** (logical 256) | n/a | **fp16** (no bf16/tf32) | ~256 (cached) | ~0.3–0.5k ex/s | ~2–3.5 h |

**Auto-adapt rule:** detect `torch.cuda.get_device_name()` → `bf16=True, tf32=True` on Ampere+ (H100/A100/L4), `fp16=True` on T4; pick batch from table; switch to CachedMNRL when VRAM < 24GB or on OOM. For 110M bases (scincl/specter2_base) roughly halve every batch.

### 4.5 Cross-encoder reranker training (optional second stage)
Train **after** the prefetcher so its hard negatives are realistic (SciLit: triplets from prefetcher top-2000).

```python
from sentence_transformers.cross_encoder import (
    CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments,
)
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", num_labels=1)   # VERIFIED Apache
# Pairs: (anchor_context, candidate_title_abstract), label 1.0 gold-cited / 0.0 hard-neg
# Gold = actual cited paper(s); negatives = prefetcher top-100 minus gold, ~4–8 per positive.

ce_args = CrossEncoderTrainingArguments(
    output_dir="p09-citerec-reranker-minilm",
    num_train_epochs=1,                       # rerankers overfit fast (1–2)
    per_device_train_batch_size=64,
    learning_rate=2e-5, warmup_ratio=0.1, bf16=True, tf32=True,
    eval_strategy="steps", eval_steps=500, save_steps=500,
    load_best_model_at_end=True,
    metric_for_best_model="eval_citerec-rerank_ndcg@10",   # match evaluator name= prefix (same gotcha)
    greater_is_better=True,
)
trainer = CrossEncoderTrainer(
    model=ce, args=ce_args, train_dataset=ce_train_ds,      # columns: sentence_pair, label
    loss=BinaryCrossEntropyLoss(ce), evaluator=ce_eval,     # CrossEncoderRerankingEvaluator over prefetcher top-K
)
trainer.train()
```
Binary BCE is the robust default (optionally graded: 1.0 directly-cited / 0.5 co-cited / 0.0 random). Inference: bi-encoder+FAISS prefetch top-100 → CE rerank to top-10 (optionally RRF with BM25 before rerank) = SciLit Prefetch+Rerank. Reranker training is ~2–3× faster per example than the bi-encoder (no corpus-embedding pass). For a SciLit-faithful variant, swap the base to `allenai/scibert_scivocab_uncased` (research-only license).

---

## 5. Agent architecture

Deterministic FSM; every tool returns a uniform `dict`; every transition logged to `ToolTrace`. The optional **LLM brain (`claude-opus-4-8`)** may only **propose a value from a closed legal set** at decision points; rules clamp to bounds and win on disagreement-by-policy. Same contract as the P08 agent.

### 5.1 States
`S0 PARSE_CONTEXT → S1 DETECT_MODE → S2 PREFETCH (dense∥BM25 → RRF) → S3 FILTER_KNOWN → S4 COVERAGE_GATE (loop≤2) → S5 RERANK_GATE → S6 DECIDE_ABSTAIN → S7 PRESENT(+optional generate) → END`. (ASCII diagram in §3.)

### 5.2 Decision points (≥5, each acting on the model's own intermediate output)

| # | State | Predicate / threshold | Rule branch | Brain may propose (clamped) |
|---|---|---|---|---|
| **D1** | S1 DETECT_MODE | `has_local_context AND len(local_context.split()) ≤ τ_ctx (60 words / 200 chars)`; `marker_present` | TRUE → **LOCAL** (query = masked context + title + abstract; short list K≈10). FALSE → **GLOBAL** (query = title+abstract; ref-set K≈20–50) | `mode ∈ {LOCAL,GLOBAL,MIXED}`; MIXED only if both context & abstract exist; rule forces L/G if a signal is missing |
| **D2** | S3 FILTER_KNOWN | per candidate: `same_paper` (id match, or title cos ≥0.95 + author overlap) → self-cite; `c.id ∈ already_cited_ids` | always drop self-cites; drop already-cited unless `GLOBAL AND show_existing` (then keep, flag); dedup by (title,authors) keep highest RRF | which already-cited to keep as "reinforcing" (closed set = current ids); rule still removes exact self-cites |
| **D3** | S4 COVERAGE_GATE | `cov = f(rrf_top1, pool_size, overlap_frac)`; fire if `rrf_top1 < 0.40 OR pool_size < 30 OR overlap_frac < 0.15` | **WIDEN**: N 200→500→1000, relax BM25 / add ≤3 expansion keywords, re-fuse; loop ≤ `max_widen=2` | `next_N ∈ {200,500,1000,2000}` + ≤3 expansion keywords (closed vocab = abstract tokens); rule caps N & widen count |
| **D4** | S5 RERANK_GATE | `margin = rrf[1].score − rrf[2].score`; `ambiguous = margin < 0.05 OR pool_size > 100` | ambiguous → CE on **top Kr** (LOCAL Kr=100, GLOBAL Kr=50); else keep RRF order, skip CE | `Kr ∈ {25,50,100,200}` + `rerank on/off`; rule forces rerank on below hard floor; clamps Kr ≤ pool_size & budget |
| **D5** | S6 DECIDE_ABSTAIN | `best = max final score`; `abstain = best < τ_abstain` (LOCAL 0.35, GLOBAL 0.25) OR all top within τ_flat | abstain → `{abstained:true, reason, nearest:top3}`; else ranked list truncated where score drops > τ_gap | `abstain ∈ {true,false}` + reason; brain cannot un-abstain below hard floor `τ_hard=0.15`; may only abstain *more* conservatively |
| **D6** *(opt)* | S7 PRESENT | `generate_on AND top1.score ≥ τ_gen AND mode∈{LOCAL,MIXED}` (SciLit Best-of-top-K: K=5–10) | fire → `Generate` (T5/LLM) with `(local_context, keywords, top-K cited abstracts)`; else list-only | `K_gen ∈ {1,5,10}` + ≤3 keywords (closed = query/candidate tokens); rule clamps K_gen ≤ confident-pool; never generates when abstained |

### 5.3 Tool contracts (typed; uniform `run() -> dict`)
All tools return `{"ok":bool,"data":...,"meta":{...},"error":str|None}`; heavy deps lazy-imported → every tool degrades to a numpy/pandas/sklearn path (TF-IDF dense, rank_bm25 / sklearn BM25-lite, sklearn cosine rerank) with no GPU libs.

```python
# ---- Shared types -----------------------------------------------------------
Query      = TypedDict("Query", {
               "citing_title": Optional[str], "citing_abstract": Optional[str],
               "local_context": Optional[str], "marker_span": Optional[Tuple[int,int]],
               "already_cited_ids": List[str]})
Candidate  = TypedDict("Candidate", {
               "paper_id": str, "title": str, "abstract": str, "authors": List[str],
               "score": float, "source": str})           # source: dense|bm25|rrf|ce
ToolResult = TypedDict("ToolResult", {"ok": bool, "data": Any, "meta": dict, "error": Optional[str]})

# ---- Stage tools ------------------------------------------------------------
class ContextParser:    # S0  -> data: Query (marker masked to CIT, local_context ~200 chars)
    def run(self, raw: Union[str, dict]) -> ToolResult: ...
class ModeDetector:     # S1/D1 -> data: {"mode": "LOCAL|GLOBAL|MIXED", "query_text": str}
    def run(self, q: Query, tau_ctx: int = 60, brain: Optional["Brain"] = None) -> ToolResult: ...
class DensePrefetch:    # S2 (BGE/SciNCL+FAISS; fallback TF-IDF+sklearn NN) -> List[Candidate] source="dense"
    def run(self, query_text: str, n: int = 200) -> ToolResult: ...
class BM25Prefetch:     # S2 (rank_bm25 / sklearn) -> List[Candidate] source="bm25"
    def run(self, query_text: str, n: int = 200) -> ToolResult: ...
class RRFFuse:          # S2 -> List[Candidate] source="rrf"; meta={"overlap_frac": float}
    def run(self, ranked_lists: List[List[Candidate]], k: int = 60) -> ToolResult: ...
class KnownCiteFilter:  # S3/D2 -> List[Candidate]; meta={"dropped_self","dropped_cited"}
    def run(self, cands: List[Candidate], q: Query, show_existing: bool = False, brain=None) -> ToolResult: ...
class CoverageGate:     # S4/D3 -> {"widen":bool,"next_n":int,"expansion_terms":List[str]}
    def run(self, cands: List[Candidate], meta: dict, tau_score=0.40, n_min=30, tau_ov=0.15, brain=None) -> ToolResult: ...
class CrossRerank:      # S5/D4 (ms-marco-MiniLM-L6-v2 / SciBERT-CE; sklearn cosine fallback)
    def run(self, q: Query, cands: List[Candidate], kr: int = 100,
            margin: float = None, tau_margin=0.05, k_big=100, brain=None) -> ToolResult: ...
class DecideAbstain:    # S6/D5 -> {"abstained":bool,"reason":str|None,"recommendations":List[Candidate]}
    def run(self, cands: List[Candidate], mode: str, tau_abstain: float = None,
            tau_hard=0.15, tau_gap=0.20, brain=None) -> ToolResult: ...
class CiteGenerator:    # S7/D6 (optional T5/LLM; off by default) -> {"citing_sentence":str,"used_ids":List[str]}
    def run(self, q: Query, top_k: List[Candidate], k_gen: int = 5, keywords: List[str] = (), brain=None) -> ToolResult: ...

# ---- Orchestration ----------------------------------------------------------
class ToolTrace:
    def log(self, state: str, tool: str, decision: Optional[str],
            rule_value: Any, brain_value: Any, chosen: Any, reason: str) -> None: ...
class Brain:            # optional claude-opus-4-8; ALWAYS returns a value in `legal`
    def propose(self, decision_id: str, context: dict, legal: list) -> Any: ...
class CiteAgent:        # FSM driver
    def recommend(self, raw, generate: bool = False, use_brain: bool = False) -> ToolResult: ...
        # data: {"mode","recommendations":[Candidate],"abstained":bool,
        #        "citing_sentence":Optional[str],"trace":List[dict]}
```

### 5.4 Worked example (manuscript sentence → recommended citations)
Input: `context = "Recent transformer rerankers improve precision but are too slow for [CITATION]."`, `citing_title = "Efficient Two-Stage Citation Recommendation"`, `mode="auto"`, `exclude_self=true`.

- **D1 (ModeDetector):** `local_context` present, 11 words ≤ 60 → rule = **LOCAL**. Brain proposes `LOCAL`. chosen=LOCAL. query_text = masked context + title.
- **S2 PREFETCH:** dense (FAISS/bge) top-200 ∥ BM25 top-200 → RRF (k=60). `rrf_top1 = 0.71`, `overlap_frac = 0.32`, pool=200.
- **D2 (KnownCiteFilter):** drops the citing paper itself (title≈match) → `dropped_self=1`; dedups 3 duplicate versions.
- **D3 (CoverageGate):** `rrf_top1 0.71 ≥ 0.40`, pool 196 ≥ 30, overlap 0.32 ≥ 0.15 → **not fired**, proceed.
- **D4 (RerankGate):** `margin = 0.71−0.68 = 0.03 < 0.05` → **ambiguous → rerank ON**, CE on top Kr=100. CE lifts `arxiv:1706.03762` (Attention Is All You Need) to score 0.8123.
- **D5 (DecideAbstain):** best 0.8123 ≥ τ_abstain 0.35 → **emit list**.
- **D6 (generate off):** rule-based stub only → `"...too slow for inference (Vaswani et al., 2017)."`

Output (abridged): `mode="local"`, `recommendations=[{paper_id:"arxiv:1706.03762", score:0.8123, prefetch_score:0.71, reranked:true, reason:"Context mentions transformer rerankers; seminal transformer paper."}, ...]`, `decisions={mode_router:"context present -> LOCAL", rerank_used:true, rerank_pairs:100, self_excluded:1, brain_used:false}`.

---

## 6. Deployment

Single FastAPI process reusing the P08 serving stack. Hot path = FAISS prefetch (always on); BM25 + cross-encoder gated; brain opt-in, OFF by default. Heavy deps lazy-imported (package imports with only numpy/pandas/sklearn + a mock retriever).

### `POST /recommend`
```jsonc
// request
{
  "context": "Recent transformer rerankers improve precision but are too slow for [CITATION].",
  "citing_title": "Efficient Two-Stage Citation Recommendation",   // optional
  "citing_abstract": "We present a prefetch-rerank pipeline ...",   // optional
  "mode": "auto",                 // local | global | auto
  "top_k": 10,
  "options": {
    "rerank": true, "use_brain": false, "exclude_self": true,
    "prefetch_k": 200, "min_year": null, "max_year": null,
    "categories": ["cs.CL"]
  }
}
```
```jsonc
// response
{
  "candidates": [{
    "paper_id": "arxiv:1706.03762", "title": "Attention Is All You Need",
    "authors": "Vaswani et al.", "year": 2017,
    "score": 0.8123, "prefetch_score": 0.71, "reranked": true,
    "reason": "Context mentions transformer rerankers; seminal transformer paper.",
    "snippet": "...the Transformer, based solely on attention mechanisms..."
  }],
  "mode": "local",
  "citation_sentence_stub": "...too slow for inference (Vaswani et al., 2017).",
  "decisions": {"mode_router":"context present -> LOCAL","bm25_used":true,"rrf":true,
                "rerank_used":true,"rerank_pairs":200,"brain_used":false,"self_excluded":1,"fallback":null},
  "timings_ms": {"embed":9,"faiss":4,"bm25":6,"rrf":1,"rerank":71,"brain":0,"total":93},
  "index_version": "arxiv2021.v3-bge-small",
  "model_version": {"retriever":"citerec-bge-small-ft@2026-06-20",
                    "reranker":"cross-encoder/ms-marco-MiniLM-L6-v2","brain":"claude-opus-4-8"}
}
```
**Mode routing (`auto`):** LOCAL if `context` non-empty; GLOBAL if only title/abstract; the `[CITATION]`/`[CITE]` marker is stripped before embedding (its presence confirms LOCAL). **Self-exclusion:** drop candidates whose id == citing id, near-exact title match, or same arXiv base version.

### Other endpoints
- `GET /healthz` — readiness: index loaded, FAISS reachable, **embedding dim == index dim** (refuses to serve on mismatch), `{status, index_version, model_version, n_papers, degraded_mode}`.
- `GET /version` — pinned `index_version`, `model_version{}`, git SHA, corpus snapshot date, build time.
- `GET /related/{paper_id}` — GLOBAL neighbors of an existing corpus paper (stored-embedding "more like this"), `?top_k=&exclude_self=true`; 404 if id absent.

### Gradio UI
Input A — manuscript paragraph with `[CITATION]` marker (LOCAL) → ranked table (title, authors, year, score, reason snippet) + generated citation-sentence stub. Input B — title+abstract (GLOBAL) → ranked reference-list suggestions. Controls: mode, top_k, rerank toggle, use_brain toggle (greyed out with tooltip when no `ANTHROPIC_API_KEY`), exclude_self. "Why this paper?" expander shows `decisions{}` + `timings_ms`. **Privacy banner** warns that enabling the brain sends manuscript text to an external API.

### CLI `citerec`
```
citerec recommend --context "..." [--title ...] [--abstract ...] \
        --mode auto --top-k 10 --rerank/--no-rerank --brain/--no-brain --json
citerec related arxiv:1706.03762 --top-k 10
citerec index build --corpus gfissore/arxiv-abstracts-2021 --index hnsw --out ./index
citerec serve --host 0.0.0.0 --port 7860
```
`--json` emits the exact `/recommend` body; human mode prints a table.

### Docker + HF Space (Docker SDK)
Multi-stage `Dockerfile` (CPU `faiss-cpu` default; CUDA via build arg). Bake a small demo index (e.g. a cs.CL slice) so the Space boots without 2M papers; full index via env `INDEX_URI`. `app.py` launches FastAPI + Gradio on `:7860`. **Brain auto-disables** when `ANTHROPIC_API_KEY` unset (toggle greys out, `decisions.brain_used=false`, deterministic rule-only reasons + template stub). Space runs fully on the permissive path (CC0 corpus, MIT/Apache models).

### Latency, scalability, versioning
- Hot path FAISS: IVF (`IVFFlat`/`IVFPQ`, tune `nprobe`) or HNSW for ~2M vectors; PQ keeps RAM modest; prefetch ~200 at single-digit ms.
- Gated CE is dominant cost (~70 ms / 200 pairs GPU); cap `prefetch_k`, batch pairs, allow `rerank:false` fast tier. Brain adds seconds — strictly opt-in.
- Index sharding by category/year for horizontal scale + category-scoped queries; merge shards via RRF.
- **Blue/green re-embed:** build new index under new `index_version`, validate Recall@K on held-out eval, atomic flip. Scores comparable only within one `index_version`. `/healthz` blocks dim mismatch.

---

## 7. Metrics, baselines & evaluation protocol

### Protocol (held-out citation edges)
Build the paper graph; for citing paper P with reference set R(P):
- **LOCAL:** per in-text marker, query = masked citation context (+ optional title/abstract); relevant = the specific paper cited there (usually single-gold → Recall@K = Hits@K). Held-out source: `saier/unarXive_citrec` test split; canonical ACL-200/RefSeer/arXiv (research-use, from GitHub) as cross-checks.
- **GLOBAL:** query = citing paper (title+abstract); relevant set = all of R(P) in corpus (multi-relevant). Held-out source: `BeIR/scidocs` + qrels; `mteb/scidocs-reranking`; `scidocs_view_cite_read`.

Split by **time or paper** (no test edge in training pairs). Candidate pool = full corpus minus citing paper & versions. Out-of-snapshot targets dropped from gold (counted as coverage loss).

### Metrics
- **Recall@K (= Hits@K)**, K ∈ {5,10,20,50,100,200,500,1000,2000} — **headline**. Report prefetch-stage Recall@{large K} and end-to-end (post-rerank) Recall@{small K} separately.
- **MRR** — primary ranking-quality, second headline.
- **MAP@K** — GLOBAL multi-relevant.
- **nDCG@K** — graded/position-aware.
- Report `timings_ms` per row (quality read against rerank latency cost).

### Baselines
1. BM25 prefetch (lexical, no training).
2. Zero-shot dense: un-fine-tuned `bge-small`, `specter2_base`, `scincl`.
3. RRF fusion of BM25 + zero-shot dense.
4. **Ablation — prefetch-only vs prefetch+rerank** (our fine-tuned bi-encoder ± `ms-marco-MiniLM-L6-v2`) — the central SciLit claim.

### Results table skeletons

**LOCAL (single-gold; Recall@K = Hits@K):**

| System | Stage | R@5 | R@10 | R@20 | R@50 | R@100 | MRR |
|---|---|---|---|---|---|---|---|
| BM25 | prefetch | | | | | | |
| bge-small (zero-shot) | prefetch | | | | | | |
| SPECTER2 (zero-shot) | prefetch | | | | | | |
| SciNCL (zero-shot) | prefetch | | | | | | |
| BM25+dense RRF | prefetch | | | | | | |
| **bge-small fine-tuned (ours)** | prefetch | | | | | | |
| **ours + cross-encoder rerank** | prefetch+rerank | | | | | | |

**GLOBAL (multi-relevant):**

| System | R@10 | R@20 | R@50 | MAP@10 | nDCG@10 | MRR |
|---|---|---|---|---|---|---|
| BM25 | | | | | | |
| SPECTER2 (zero-shot) | | | | | | |
| **ours (ft + rerank)** | | | | | | |

> Reference targets from HAtten/SciLit (for sanity, not the same corpus): ACL-200 MRR 0.531 / R@10 0.779; RefSeer 0.380 / 0.623; arXiv 0.278 / 0.475.

---

## 8. Risks, limitations, ethics

| # | Risk | Why it matters | Mitigation |
|---|---|---|---|
| 1 | Popularity / Matthew-effect bias | dense+BM25 over-rank highly-cited papers → feedback loop burying niche/new work | report citation-count distribution + long-tail coverage; offer popularity-debiasing (down-weight by log citation count); evaluate head vs tail Recall separately |
| 2 | Self-citation gaming | authors phrase context to surface own work; GLOBAL trivially returns the citing paper | `exclude_self` **on by default** (id / near-dup title / same arXiv-base versions); cap same-author fraction; log self-recommendation rate |
| 3 | Coverage & recency | `arxiv-abstracts-2021` ends 2021, arXiv-only (no post-2021, no non-arXiv venues/books) | display `index_version` + snapshot date; banner "corpus = arXiv through 2021"; blue/green re-embed; never claim exhaustiveness |
| 4 | Missing-citation false confidence | always returns a ranked list even when no good citation exists | **score-threshold abstain** ("no strong candidate") instead of forcing top-k; always return verifiable `paper_id` + snippet; system suggests, never auto-inserts |
| 5 | Hallucinated citation sentences | brain can fabricate a sentence or misattribute a claim | default stub = rule-based `(Author, Year)` over a real `paper_id`; brain only *polishes* phrasing, never sources the id; label brain text "draft — verify" |
| 6 | Query privacy (unpublished text) | LOCAL context = unpublished manuscript prose; sending to external brain leaks pre-publication work | **brain opt-in, OFF by default**; retrieval/rerank fully local (no network on core path); per-request consent + privacy banner; auto-disable w/o key; no raw-context logging when brain off |
| 7 | Citation cartels / coordinated gaming | wording tuned to repeatedly surface a clique; signals reverse-engineerable | treat outputs as suggestions; rate-limit; log query patterns; don't expose raw internal scores; diversity constraints |
| 8 | Dual-use / academic integrity | "citation laundering" — citing without reading | position as discovery/recall aid; require human verification; surface snippet+abstract before citing; document intended use |
| 9 | Domain / language bias | arXiv skews STEM/English; SPECTER2/SciNCL CS-heavy → weak for humanities/non-English | state scope limits; report per-category Recall; don't deploy cross-discipline without re-eval |
| 10 | License hygiene of training edges | mining contexts from full text may pull non-permissive sources | core path stays permissive (corpus CC0; bge MIT / SPECTER2 Apache / SciNCL MIT; reranker Apache); flag CC-BY-NC (citeworth) / unlicensed (scibert, sentence-transformers/specter) as research-only; keep out of shippable model |

---

## 9. Repo module map + port audit + offline fallback

Package `src/citerec/` mirrors P08's `src/scisearch/` shape (P08 read at `D:\NLP Industry Projects\08_Scientific_Literature_Search\src\scisearch\`).

### Module map

| Module | Responsibility |
|---|---|
| `config.py` | dataclass config; `CitationConfig` (cite dataset id/config, local/global mode flags, self-cite/already-cited filter flags); `DataConfig` → scirepeval + corpus `gfissore/arxiv-abstracts-2021` |
| `data/corpus.py` | load+normalize corpus → `Paper{id,title,abstract,authors,fields(=categories),year(parsed from versions/id),cited_ids}`; `text="title. abstract"` |
| `data/citation_pairs.py` | **NEW** — build real citation edges from scirepeval `(query,pos,neg)` + unarXive LOCAL pairs + synthetic local-context construction + hard-negative mining (BM25 + iterative re-prefetch, false-negative scrub) |
| `data/samples.py` | `seed_corpus.jsonl` (~200–500 papers + hand-set citation links + local-context sentences) for zero-network offline runs |
| `data/download_dataset.py` | dataset loaders retargeted at scirepeval cite_prediction + BeIR/scidocs + unarXive_citrec |
| `models/retriever.py` | bi-encoder wrapper; loads the citation-fine-tuned checkpoint |
| `models/vector_store.py` | FAISS dense index (dim = encoder dim; guard mismatch) |
| `models/bm25.py` | lexical index over title+abstract (rank_bm25 / sklearn fallback) |
| `models/reranker.py` | cross-encoder + identity fallback; scores (context, candidate) |
| `models/model_registry.py` | versioning/metadata (`index_version`, `model_version{}`) |
| `search/hybrid.py` | RRF / minmax fusion |
| `search/engine.py` | dense+BM25+RRF+rerank pipeline = SciLit prefetch+rerank |
| `search/{facets,expand,clusters}.py` | optional faceting/exploration over recommendations |
| `agent/state.py`,`policy.py`,`tools.py` | FSM scaffolding (steps/trace/timing) + the typed tools of §5.3 |
| `agent/cite_agent.py` | **NEW** — the PREFETCH→FILTER→RERANK→ABSTAIN FSM with mode routing |
| `agent/llm_orchestrator.py` | optional `claude-opus-4-8` brain (propose-from-legal-set) |
| `training/train_retriever.py` | retargeted to `(context/citing → cited)` MNRL pairs from `citation_pairs.py`; bge/scincl/specter2 bases |
| `training/train_reranker.py` | **NEW** — CE fine-tune on (context, candidate, label) triplets from prefetcher top-K |
| `training/metrics.py` | `evaluate_ir` (Recall@k/MRR/nDCG) **+ MAP@k** |
| `training/{evaluate,tune}.py` | eval/tuning loop over citation eval sets |
| `analysis/{latency,error_analysis}.py` | latency harness + citation-rec error modes (missed-cite, self-cite leakage) |
| `api/{main,schemas,dependencies,ui}.py` | FastAPI skeleton + `/recommend` + `/related/{id}` + Gradio |
| `autoreport/*`, `monitoring/drift_report.py`, `grading/checklist.py`, `automation/autopilot.py` | report/slides, drift monitoring, rubric checklist, end-to-end build runner |
| `cli.py`, `logging_utils.py` | CLI (`recommend`/`related`/`index`/`serve`/`train-reranker`) + logging |

### PORT-FROM-P08 vs BUILD-NEW audit
Net: ~70% of P08 ports verbatim (all retrieval/index/fusion/rerank/registry/serving/report/monitoring/grading infra). New surface = 4 focused additions: `data/citation_pairs.py`, `training/train_reranker.py` + retargeted `train_retriever`, the PREFETCH→RERANK+filter agent, MAP metric, and `/recommend`.

| P08 module | P09 fate | Note |
|---|---|---|
| `config.py` | **PORT (extend)** | add `CitationConfig`; point `DataConfig` at scirepeval; corpus unchanged |
| `data/corpus.py` | **PORT (extend `Paper`)** | add `authors`, `year`, `cited_ids` |
| `data/samples.py` | **CHANGE** | → `seed_corpus.jsonl` with citation edges + local contexts |
| `data/pairs.py` (synthetic title→abstract) | **BUILD-NEW → `data/citation_pairs.py`** | real citation edges + LOCAL contexts — core new supervision |
| `data/download_dataset.py` | **PORT (retarget)** | scirepeval + BeIR/scidocs + unarXive |
| `models/vector_store.py` / `bm25.py` / `retriever.py` / `reranker.py` / `model_registry.py` | **PORT-AS-IS** | dense+lexical+CE+registry unchanged |
| `search/hybrid.py` / `engine.py` / `{facets,expand,clusters}.py` | **PORT-AS-IS (light)** | RRF + prefetch+rerank pipeline = SciLit |
| `agent/search_agent.py`+`tools.py`+`state.py`+`policy.py` | **CHANGE → cite agent** | reframe FSM: mode-detect → prefetch → rerank → filter (self/already-cited); reuse step/trace scaffolding |
| `agent/llm_orchestrator.py` | **PORT-AS-IS** | optional brain unchanged |
| `training/train_retriever.py` | **CHANGE** | same MNRL machinery; swap to (context→cited) pairs |
| `training/` reranker | **BUILD-NEW → `training/train_reranker.py`** | P08 had no reranker training |
| `training/metrics.py` | **PORT (+MAP)** | Recall@k/MRR/nDCG present; add MAP@k |
| `training/{evaluate,tune}.py` | **PORT-AS-IS** | reused against citation eval sets |
| `analysis/{latency,error_analysis}.py` | **CHANGE (light)** | citation-rec error modes + Recall/MRR/MAP curves |
| `api/{main,schemas,dependencies,ui}.py` | **PORT (+`/recommend`,`/related`)** | reuse FastAPI skeleton |
| `autoreport/*`, `monitoring/*`, `grading/*`, `automation/*` | **PORT-AS-IS** | report/slides/drift/checklist/autopilot reused |
| `cli.py`, `logging_utils.py` | **PORT (+subcommands)** | add `recommend`/`related`/`train-reranker` |

### Offline-fallback design
The package must import and run end-to-end with **only numpy/pandas/sklearn** (no torch/faiss/sentence-transformers/transformers/datasets/anthropic, no network):
- **Corpus:** `data/samples.py` → `seed_corpus.jsonl` (~200–500 papers with `{id,title,abstract,authors,fields,year,cited_ids}` + a few hand-set citation links + local-context sentences). Mirrors P08's `data/samples.py` mini-corpus.
- **Dense retriever fallback:** sklearn `TfidfVectorizer` + cosine NN in place of bge/FAISS (degraded `DensePrefetch`).
- **BM25 fallback:** `rank_bm25` if present, else sklearn BM25-lite over title+abstract.
- **Reranker fallback:** sklearn cosine over (context, candidate) TF-IDF vectors (identity-rerank degraded `CrossRerank`).
- **Brain:** auto-disabled without `ANTHROPIC_API_KEY` → deterministic rule-only decisions, template `(Author, Year)` stub, `decisions.brain_used=false`.
- **Metrics:** `evaluate_ir` (+MAP) runs on the seed corpus's hand-set citation edges with pure numpy.
- **Honest data note:** `gfissore/arxiv-abstracts-2021` has **no citation edges** — it is only the candidate pool/offline base; real citation supervision comes from scirepeval (GLOBAL) and unarXive_citrec (LOCAL), both of which bundle the candidate text so training never depends on the arxiv corpus. For arxiv-anchored LOCAL pairs, synthesize (clearly labeled weak supervision) and evaluate on real held-out edges.

---

**Build order:** (1) port P08 infra + `seed_corpus.jsonl` offline path; (2) wire datasets (`data/citation_pairs.py`, download_dataset); (3) fine-tune bi-encoder (scirepeval + unarXive, GPU-adaptive MNRL); (4) build FAISS+BM25 indices over arxiv corpus; (5) `cite_agent.py` FSM + tools + decisions; (6) optional `train_reranker.py`; (7) `/recommend` API + Gradio + CLI + Docker/Space; (8) eval protocol §7 + results tables; (9) reports/monitoring/grading. License-clean default path throughout: corpus CC0, models MIT/Apache, brain opt-in.