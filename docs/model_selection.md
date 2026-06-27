# P09 — Model Selection & Optimization (Section I.5)

> Project: **Citation Recommendation System** — NLP-in-Industry final assignment (P09).
> Author: Le Dinh Minh Quan (student 23127460).
> Source of truth: `docs/DESIGN_BRIEF.md` (verified HF ids on 2026-06-26 under user `ledinhminhquan`).
> Reference designs: **SciLit** (Gu et al., ACL 2023 demo, [arXiv:2306.03535](https://arxiv.org/abs/2306.03535)) and **Local Citation Recommendation with HAtten** (Gu et al., ECIR 2022, [arXiv:2112.01206](https://arxiv.org/abs/2112.01206)).

This document explains **which models the `citerec` system trains and serves, why those choices win over the alternatives, how they are tuned, and what trade-offs were accepted**. It is the model-selection counterpart to the dataset and architecture sections of the design brief.

---

## 1. Summary of the decision

| Decision | Choice | License | Why |
|---|---|---|---|
| **Architecture** | Two-stage **Prefetch → Rerank** (SciLit/HAtten design) | — | Recall-oriented cheap first stage + precision-oriented expensive second stage; the only design that scales to ~2M candidates while still being accurate at top-10 |
| **Trainable core** | `context → cited-paper` **bi-encoder** fine-tuned with **MultipleNegativesRankingLoss** on **real citation edges** | — | The citation edge *is* the gold label; one encoder serves both LOCAL and GLOBAL modes |
| **Bi-encoder base (default)** | `BAAI/bge-small-en-v1.5` — 33.4M params, **384-d** | **MIT** | Smallest FAISS index, fastest path, fits the T4 tier; P08 carry-over |
| **Bi-encoder base (domain primary)** | `malteos/scincl` — 109.9M, **768-d** | **MIT** | SciNCL is citation-neighbourhood contrastive on S2ORC → best citation-graph prior, closest to the supervision signal |
| **Bi-encoder base (domain alt / ensemble)** | `allenai/specter2_base` (+ proximity adapter) — **768-d** | **Apache-2.0** | Link-prediction/citation geometry; strong cross-check / ensemble member |
| **768-d index-compatible fallback** | `BAAI/bge-base-en-v1.5` — 109.5M, **768-d** | **MIT** | Hot-swap with SciNCL/SPECTER2 without re-dimensioning the FAISS index |
| **Reranker (primary)** | `cross-encoder/ms-marco-MiniLM-L6-v2` — 22.7M | **Apache-2.0** | Tiny, fast, P08 default; gated so latency stays bounded |
| **Reranker (stronger, L4/A100)** | `BAAI/bge-reranker-base` — 278.0M | **MIT** | XLM-RoBERTa cross-encoder; quality tier |
| **Reranker (max quality, A100/H100)** | `BAAI/bge-reranker-v2-m3` — 567.8M | **Apache-2.0** | Heavy multilingual; reserved for the best-GPU profile |
| **Optional LLM brain** | `claude-opus-4-8` | Anthropic API | Opt-in, **OFF by default** (privacy); only *proposes* values from a closed legal set |

**License posture of the shippable path.** The default deployable pipeline is fully permissive: corpus `gfissore/arxiv-abstracts-2021` (**CC0-1.0**), bi-encoder bge-small / SciNCL (**MIT**) or SPECTER2 (**Apache-2.0**), reranker `ms-marco-MiniLM-L6-v2` (**Apache-2.0**). Two strong-but-encumbered options are flagged **research-only** and never enter the redistributable model:

- `allenai/scibert_scivocab_uncased` — **NO LICENSE TAG** (SciLit/HAtten's actual reranker base; usable only as a research reproduction).
- `allenai/scirepeval` cite-prediction configs — **ODC-BY** (benchmark-level; S2ORC/S2AG terms) → research-only for redistribution; fine for training the encoder we ship as long as the *weights* derived from it are kept on the research track unless terms are cleared.
- `sentence-transformers/specter` `triplet` config — **unverified license** (smoke-test only).

---

## 2. Why two-stage Prefetch → Rerank (vs the alternatives)

The corpus is ~2M papers. The product has to return a *short, precise* list (top-5/top-10) for a citation context, while still being able to *recall* the right paper out of millions. No single model does both well:

```
                Prefetch (recall, cheap)             Rerank (precision, expensive)
  query ──►  dense bi-encoder (FAISS)  ─┐
             BM25 (rank_bm25)           ├─ RRF (k=60) ─► top-N pool ─► gated cross-encoder ─► top-10
                                        ┘                              (run only when ambiguous)
```

### 2.1 The candidate designs we compared

| Design | First stage | Second stage | Verdict |
|---|---|---|---|
| **A. Cross-encoder only** | — | CE over all candidates | **Rejected.** A cross-encoder must run a full transformer forward pass per `(query, candidate)` pair. Scoring 2M pairs per query is infeasible (seconds–minutes/query). Accurate but not scalable. |
| **B. Bi-encoder only (prefetch-only)** | dense + BM25 + RRF | — | **Strong baseline, kept as the fast tier.** Single-digit ms prefetch, scales to millions. But top-10 precision is capped: a bi-encoder compresses query and document into independent vectors, so it cannot model fine-grained token interaction. This is the gap the reranker closes. |
| **C. Two-stage Prefetch → Rerank (CHOSEN)** | dense + BM25 + RRF → top-N | cross-encoder on top-Kr | **Chosen.** Cheap recall-heavy first stage narrows ~2M → ~200; expensive precision second stage reorders only that small pool. This is exactly SciLit's design and HAtten's prefetch+rerank claim. |

### 2.2 SciLit / HAtten as the reference, and where we differ

- **SciLit** (ACL 2023 demo) uses a prefetcher (bi-encoder + sparse) followed by a fine-tuned reranker, training the reranker on triplets drawn from the prefetcher's **top-2000**.
- **HAtten / Local-Citation-Recommendation** (ECIR 2022) trains the prefetcher iteratively (train → re-embed → re-prefetch) and uses a **SciBERT** cross-encoder reranker; it keeps **200 characters around the citation marker** as the local context.

We faithfully reproduce the *design* but make three license-and-scale-driven substitutions documented in the brief:

1. **Reranker base** is `ms-marco-MiniLM-L6-v2` (Apache) by default instead of SciBERT (no license tag). SciBERT remains available as a `--scibert` research-only variant for a SciLit-faithful run.
2. **Prefetcher base** is bge-small (MIT, 384-d) or SciNCL (MIT, 768-d) — both license-clean — rather than any `nianlonggu/*` checkpoint (those **do not exist on the HF Hub**; `https://huggingface.co/nianlonggu` → 404, so they are never hardcoded in Colab).
3. We add **RRF fusion of dense + BM25** at the prefetch stage (carried from the P08 `scisearch` stack) for a stronger, more robust candidate pool than dense-alone.

### 2.3 Why a *gated* reranker

The cross-encoder is the dominant latency cost (~70 ms / 200 pairs on GPU vs single-digit ms for prefetch). Running it on every query wastes budget when the prefetch ranking is already unambiguous. The agent's **decision D4 (RERANK_GATE)** therefore runs the CE only when the result is *ambiguous*:

```
margin = rrf[1].score − rrf[2].score
ambiguous = (margin < τ_margin=0.05) OR (pool_size > k_big=100)
```

If ambiguous → rerank top-Kr (LOCAL Kr=100, GLOBAL Kr=50); otherwise keep the RRF order and skip the CE entirely. This buys most of the reranker's accuracy at a fraction of its average latency.

---

## 3. The trainable core — `context → cited-paper` bi-encoder

### 3.1 What we train and why the supervision is strong

Unlike P08, which trained on *synthetic* title→abstract pairs, P09 trains on the **real citation edge**: the positive document is the paper that was *actually cited*. One encoder serves both modes by changing only the anchor pooling:

```
LOCAL  anchor = "[CONTEXT] {left_context} {right_context} [TITLE] {citing_title} [ABS] {citing_abstract}"
GLOBAL anchor = "[TITLE] {citing_title} [ABS] {citing_abstract}"
positive doc  = "[TITLE] {cited_title} [ABS] {cited_abstract}"   # abstract truncated ~250 words
```

The citation marker is masked (`[1]` / `(Smith, 2019)` → `[CIT]`/`[MASK]`) so the model cannot cheat off it; HAtten keeps 200 chars around the marker. Positives come from three streams (verified in the brief):

1. **`allenai/scirepeval` cfg `cite_prediction`** (676.1K train triplets, ODC-BY) — paper→paper (GLOBAL-style) edges with a pre-mined hard negative. Drop-in `(anchor=query, positive=pos, negative=neg)`. Scale path: `cite_prediction_new` (6.2M).
2. **`saier/unarXive_citrec`** (CC-BY-SA-4.0) — the only verified permissive HF source of true **(context → cited)** LOCAL pairs; target is an OpenAlex id, hydrated to title+abstract.
3. **Synthetic weak positives** over `gfissore/arxiv-abstracts-2021` (CC0) — clearly labelled, lower-weight, warm-up only; **never** used for evaluation.

### 3.2 Why these encoder bases (justification per candidate)

- **`BAAI/bge-small-en-v1.5` (default, MIT, 384-d).** The 384-d index is the cheapest to store and search, and the model fine-tunes fastest — it is the T4/Colab-free path. It is also the P08 carry-over, so the whole serving stack already supports it. Trade-off: a general-domain MiniLM-class encoder has a weaker scientific prior than SciNCL/SPECTER2, which is precisely what fine-tuning on citation edges compensates for.
- **`malteos/scincl` (domain primary, MIT, 768-d).** SciNCL is pretrained with citation-neighbourhood contrastive learning on S2ORC — i.e. its pretraining objective is *almost the same shape* as our supervision (nearby-in-citation-graph = similar). It is the **best citation-graph prior** and a single-file `sentence-transformers` model, trivial to fine-tune. Chosen as the domain primary whenever a 768-d index is affordable.
- **`allenai/specter2_base` + proximity adapter (Apache, 768-d).** SPECTER2's proximity adapter encodes link-prediction/citation geometry; the `specter2_adhoc_query` adapter targets short-query LOCAL mode. CLS pooling, needs the `adapters` lib. Used as the strong cross-check / ensemble member.
- **`BAAI/bge-base-en-v1.5` (fallback, MIT, 768-d).** Index-dimension-compatible with SciNCL/SPECTER2, so it can hot-swap into a 768-d index without re-dimensioning.

> **Load-critical constraint.** The FAISS index dimension must equal the encoder output dimension — 384-d and 768-d vectors cannot share one index. `/healthz` refuses to serve on a dim mismatch. This is why the brief separates the 384-d default from the 768-d domain tier and provides a 768-d MIT fallback.

### 3.3 Why MultipleNegativesRankingLoss (MNRL)

MNRL treats every *other* positive in the batch as a negative, so a single batch of `B` pairs yields `B−1` in-batch negatives per anchor for free. It matches the retrieval objective directly (pull the cited paper close, push everything else away) and is the standard `sentence-transformers` loss for contrastive retrieval. With one explicit mined hard negative per anchor plus in-batch negatives, the effective negative pool is large at near-zero extra cost. The key knob is therefore **batch size = negative count**.

---

## 4. Hyperparameter tuning

### 4.1 Training configuration (from the brief)

```python
from sentence_transformers import (
    SentenceTransformer, SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.losses import MultipleNegativesRankingLoss   # CachedMNRL for low VRAM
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

### 4.2 What gets tuned, and what it controls

| Hyperparameter | Search / value | Rationale |
|---|---|---|
| **Learning rate** | grid `{1e-5, 2e-5, 3e-5, 5e-5}`; default **2e-5** | Standard transformer fine-tuning band; 2e-5 with cosine + 10% warmup is the robust default. Too high destabilises the contrastive geometry; too low underfits 0.7M+ triplets. |
| **Batch size** | per GPU table (32 logical → 256 real); **bigger is better** | In MNRL the batch *is* the in-batch-negative count. Larger batch = harder, more informative contrast = better retrieval. The single most impactful knob. |
| **`gradient_accumulation_steps`** | **1** | Grad-accum does **not** add in-batch negatives (it only averages gradients across micro-batches). To grow the negative pool on small GPUs, switch the loss to **CachedMNRL**, not grad-accum. |
| **Epochs** | bi-encoder **1–2** (2 = sweet spot); reranker **1** | Scale + diversity beat epochs; rerankers overfit fast. Select the early IR-metric peak. |
| **`scale` (MNRL temperature)** | **20.0** | The `sentence-transformers` recommended logit scale for cosine similarity; sharpens the softmax over negatives. |
| **`BatchSamplers.NO_DUPLICATES`** | **mandatory** | Prevents a true positive from appearing as another row's in-batch negative (a false negative that poisons MNRL). |
| **Precision** | `bf16+tf32` on Ampere+ (H100/A100/L4); `fp16` on T4 | T4 has no bf16/tf32; auto-detected via `torch.cuda.get_device_name()`. |
| **Max sequence / positive truncation** | seq 256; positive abstract ~250 words | Mild truncation stops the model memorising abstract tails. |

### 4.3 Low-VRAM strategy — CachedMultipleNegativesRankingLoss

On a T4 (16 GB) or L4 (24 GB) you cannot fit a batch of 256. Because grad-accum does not increase in-batch negatives, the correct fix is **GradCache**: `CachedMultipleNegativesRankingLoss` with `mini_batch_size=16–32` simulates an effective negative pool of 256–512 while only a mini-batch is resident in memory. This is the designated T4/L4 path.

### 4.4 Metric-key GOTCHA (do not skip)

`metric_for_best_model` must equal `eval_` + the evaluator `name=` + `_` + metric, i.e. **`eval_citerec-val_cosine_ndcg@10`**. Writing `"ndcg@10"` silently breaks `load_best_model_at_end` with a `KeyError`. Log one eval step and copy the exact printed key. **Always select by an IR metric (nDCG@10 / Recall@K / MRR), never `eval_loss`** — MNRL loss keeps dropping while retrieval quality plateaus or overfits.

### 4.5 Hard-negative mining (SciLit-style iterative refresh)

- **Round 0:** the pre-mined `neg` already in `cite_prediction` + BM25 top-K over the corpus **minus the gold** (lexically close, semantically wrong).
- **Round 1+:** after epoch 1, re-embed the corpus with the current checkpoint, prefetch top-K (K≈50–100) per anchor, **remove the gold and any other true citations of the anchor** (false-negative scrub — co-citations are the dangerous trap), and sample the rest. This train → re-embed → re-prefetch loop is HAtten's biggest single quality jump.

### 4.6 GPU-profile table (676K `cite_prediction`, bge-small, seq 256, ~2 epochs)

| GPU (VRAM) | Loss / strategy | `train_batch_size` | grad-accum | Precision | Effective neg pool | Throughput | ~Time/2ep |
|---|---|---|---|---|---|---|---|
| **H100 80GB** | MNRL | **256** (try 384) | 1 | bf16+tf32 | ~256–384 | ~3.5–4.5k ex/s | **~10–15 min** |
| **A100 40/80GB** | MNRL | **128** (160 on 80GB) | 1 | bf16+tf32 | ~128–160 | ~2–3k ex/s | ~20–30 min |
| **L4 24GB** | MNRL (or CachedMNRL) | **64** | 1 (or 2) | bf16 | ~64 (more via Cached) | ~0.8–1.2k ex/s | ~45–70 min |
| **T4 16GB** | **CachedMNRL** `mini_batch_size=16` | **32** (logical 256) | n/a | **fp16** (no bf16/tf32) | ~256 (cached) | ~0.3–0.5k ex/s | ~2–3.5 h |

**Auto-adapt rule.** Detect `torch.cuda.get_device_name()` → `bf16=True, tf32=True` on Ampere+ (H100/A100/L4), `fp16=True` on T4; pick batch from the table; switch to CachedMNRL when VRAM < 24 GB or on OOM. For the 110M-param 768-d bases (SciNCL / SPECTER2_base), roughly **halve every batch**.

---

## 5. Cross-encoder reranker training (optional second stage)

Train the reranker **after** the prefetcher so its hard negatives are realistic — SciLit draws reranker triplets from the prefetcher's top-2000.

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

- **Loss:** `BinaryCrossEntropyLoss` is the robust default (optionally graded: 1.0 directly-cited / 0.5 co-cited / 0.0 random).
- **Negatives:** prefetcher top-100 minus gold, ~4–8 per positive — these are the realistic confusers the deployed CE will actually see.
- **Cost:** reranker training is ~2–3× faster per example than the bi-encoder (no corpus-embedding pass).
- **Inference:** bi-encoder + FAISS prefetch top-100 → CE rerank to top-10 (optionally RRF with BM25 before rerank) = the SciLit Prefetch+Rerank pipeline.
- **SciLit-faithful variant:** swap the base to `allenai/scibert_scivocab_uncased` (research-only, no license tag) behind a `--scibert` flag.

---

## 6. Baselines & expected gains

The evaluation (Section I.7) compares the trained system against four baseline classes. The fine-tuning contribution is demonstrated as the lift from zero-shot → fine-tuned, and from prefetch-only → prefetch+rerank.

| # | Baseline | Training | Purpose |
|---|---|---|---|
| 1 | **BM25** prefetch | none (lexical) | Floor; shows how far pure lexical overlap gets |
| 2 | **Zero-shot dense**: `bge-small`, `specter2_base`, `scincl` | none | Isolates the value of fine-tuning on citation edges |
| 3 | **RRF fusion** of BM25 + zero-shot dense | none | Shows hybrid gain before any training |
| 4 | **Ablation — prefetch-only vs prefetch+rerank** (fine-tuned bge-small ± `ms-marco-MiniLM-L6-v2`) | bi-encoder (+reranker) | **The central SciLit claim** |

**Expected pattern** (SciLit's headline; arXiv-like corpus): Recall@10 ≈ **0.28 prefetch-only → ≈ 0.45 reranked**. HAtten/SciLit reference targets for sanity (different corpora): ACL-200 MRR 0.531 / R@10 0.779; RefSeer 0.380 / 0.623; arXiv 0.278 / 0.475.

### Result-table skeletons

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

---

## 7. Trade-offs

### 7.1 Accuracy vs speed

| Lever | Faster / cheaper | More accurate | How we resolve it |
|---|---|---|---|
| Reranker on/off | prefetch-only (single-digit ms) | + cross-encoder (~70 ms/200 pairs) | **Gated** by D4: rerank only when `margin < 0.05` or `pool > 100`. `rerank:false` is also exposed as an explicit fast API tier. |
| Reranker size | MiniLM-L6 (22.7M) | bge-reranker-base (278M) / v2-m3 (567.8M) | Pick by GPU profile; MiniLM default keeps p95 bounded, heavy rerankers reserved for A100/H100. |
| Encoder dim | bge-small 384-d (small index, fast NN) | SciNCL/SPECTER2 768-d (stronger prior) | 384-d default for the T4/free tier; 768-d domain tier when index storage is affordable. |
| Prefetch breadth `N` | small N (less RAM/latency) | large N (higher recall ceiling) | Adaptive: D3 COVERAGE_GATE widens `N` 200→500→1000 only when coverage is low (≤2 widen loops). |
| FAISS index type | `IVFPQ` (modest RAM) | `IVFFlat`/`HNSW` (exact-ish) | PQ keeps ~2M vectors in modest RAM; tune `nprobe` for the recall/latency point. |

### 7.2 Complexity vs maintainability

- **Two stages, not three.** Dense+BM25+RRF+CE is the minimum that delivers both recall and precision; we did **not** add learned fusion, multi-vector (ColBERT-style) retrieval, or graph-neural re-ranking — each adds training and serving complexity disproportionate to a coursework system.
- **One trained encoder for both modes.** LOCAL and GLOBAL differ only in anchor pooling of the same citation edges, so there is a single checkpoint to train, version, and serve.
- **Lazy imports + numpy/pandas/sklearn fallback.** Every model wrapper degrades to a pure-sklearn path (TF-IDF dense, sklearn BM25-lite, cosine rerank) so the `citerec` package imports and runs with no torch/faiss/transformers and no network. This trades a small accuracy loss in the fallback for guaranteed importability and offline grading.
- **Blue/green re-embed + dim guard.** New encoder → new `index_version`, validate Recall@K on held-out eval, atomic flip; `/healthz` blocks an embedding-dim ≠ index-dim mismatch. Scores are comparable only within one `index_version`.
- **Optional LLM brain is strictly additive.** `claude-opus-4-8` may only *propose a value from a closed legal set* at decision points; rules clamp to bounds and win by policy. It is OFF by default (privacy) and auto-disabled without `ANTHROPIC_API_KEY`, so the core pipeline stays deterministic and reproducible.

---

## 8. Anti-overfitting checklist (model-quality guardrails)

- **Scale + diversity beat epochs** — ≥0.5–1M triplets across many arXiv categories; do not over-epoch a small slice.
- **1–2 epochs** bi-encoder, **1** reranker; watch the IR metric for the early peak.
- **`BatchSamplers.NO_DUPLICATES`** — mandatory with MNRL.
- **No train/val leakage at the paper level** — split by **citing-paper, not by edge**; no paper in val appears in any train pair.
- **False-negative scrub** when mining hard negatives (exclude actual citations of the anchor; co-citations are the classic trap).
- **Evaluate by IR metric, not loss**; `load_best_model_at_end` on that metric.
- **Mild positive truncation** (~250 words) to stop memorising abstract tails.
- **Validate cross-domain** — hold out a few categories entirely.

---

## 9. Implementation pointers (where this lives in `citerec`)

| Concern | Module / function |
|---|---|
| Bi-encoder wrapper (loads fine-tuned checkpoint) | `models/retriever.py` |
| FAISS dense index (dim guard) | `models/vector_store.py` |
| BM25 lexical index (rank_bm25 / sklearn fallback) | `models/bm25.py` |
| Cross-encoder + identity fallback | `models/reranker.py` |
| `index_version` / `model_version{}` metadata | `models/model_registry.py` |
| Citation-edge / hard-negative dataset build | `data/citation_pairs.py` |
| Bi-encoder fine-tuning (MNRL) | `training/train_retriever.py` |
| Cross-encoder fine-tuning (BCE) | `training/train_reranker.py` |
| Recall@k / MRR / nDCG / **MAP@k** | `training/metrics.py` (`evaluate_ir`) |
| Prefetch → rerank pipeline | `search/engine.py`, `search/hybrid.py` |
| Gated-rerank / abstain decisions | `agent/cite_agent.py` (D4 RERANK_GATE, D5 DECIDE_ABSTAIN) |

---

### Appendix — model id quick reference

| Role | HF id | Params / dim | License |
|---|---|---|---|
| Bi-encoder default | `BAAI/bge-small-en-v1.5` | 33.4M / 384-d | MIT |
| Bi-encoder domain primary | `malteos/scincl` | 109.9M / 768-d | MIT |
| Bi-encoder domain alt | `allenai/specter2_base` | bert-base / 768-d | Apache-2.0 |
| Bi-encoder 768-d fallback | `BAAI/bge-base-en-v1.5` | 109.5M / 768-d | MIT |
| Reranker primary | `cross-encoder/ms-marco-MiniLM-L6-v2` | 22.7M | Apache-2.0 |
| Reranker domain (research-only) | `allenai/scibert_scivocab_uncased` | bert-base / 768-d | **no license tag** |
| Reranker stronger | `BAAI/bge-reranker-base` | 278.0M | MIT |
| Reranker max quality | `BAAI/bge-reranker-v2-m3` | 567.8M | Apache-2.0 |
| Corpus | `gfissore/arxiv-abstracts-2021` | ~2.0M papers | CC0-1.0 |
| Citation supervision (GLOBAL) | `allenai/scirepeval` `cite_prediction` | 676.1K triplets | ODC-BY (research) |
| Citation supervision (LOCAL) | `saier/unarXive_citrec` | 1.9M paragraphs | CC-BY-SA-4.0 |
| Optional LLM brain | `claude-opus-4-8` | — | Anthropic API (opt-in) |
