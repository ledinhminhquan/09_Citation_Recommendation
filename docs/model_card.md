# Model Card — `citerec` context→cited-paper bi-encoder (+ cross-encoder reranker)

> Project **P09 — Citation Recommendation System** (NLP-in-Industry final assignment).
> Author: **Le Dinh Minh Quan**, student **23127460**.
> Reference design: **SciLit** (Gu et al., ACL 2023 demo, [arXiv:2306.03535](https://arxiv.org/abs/2306.03535)) + **Local Citation Recommendation with HAtten** (Gu et al., ECIR 2022, [arXiv:2112.01206](https://arxiv.org/abs/2112.01206)).
> Package: `citerec`. Trainable core file: `training/train_retriever.py` (bi-encoder), `training/train_reranker.py` (reranker).
> All Hugging Face ids in this card were verified on the HF Hub on **2026-06-26** under user `ledinhminhquan`.

This card follows the Mitchell et al. (2019) Model Card schema. It documents **two trained artifacts** that together implement SciLit's *Prefetch + Rerank* design:

1. **`citerec-biencoder`** — a fine-tuned **context → cited-paper bi-encoder** (the SciLit/HAtten "prefetcher"). This is the primary trainable contribution.
2. **`citerec-reranker`** — an optional fine-tuned **(context, candidate) cross-encoder** that re-scores the prefetcher's top-K. Gated, off the hot path unless ambiguity is detected.

---

## 1. Model details

### 1.1 Overview

| Field | `citerec-biencoder` | `citerec-reranker` (optional) |
|---|---|---|
| Task | Dense retrieval — embed citation context and candidate papers into a shared space | Pairwise relevance scoring of `(context, candidate)` |
| Architecture | Sentence-Transformer bi-encoder (two-tower, shared weights) | Cross-encoder (single transformer, `num_labels=1`) |
| Output | Fixed-length L2-normalizable embedding; cosine similarity used at inference | Single relevance logit per `(context, candidate)` pair |
| Role in pipeline | **S2 PREFETCH** (dense leg, fused with BM25 via RRF) | **S5 RERANK_GATE** (gated cross-encoder) |
| Default base | `BAAI/bge-small-en-v1.5` | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Loss | `MultipleNegativesRankingLoss` (MNRL) | `BinaryCrossEntropyLoss` |
| Trainer | `SentenceTransformerTrainer` (ST v3+) | `CrossEncoderTrainer` (ST v3+) |

### 1.2 Base-model options (all verified on the Hub)

The bi-encoder can be initialized from any of the following bases. The **default lightweight path** is `bge-small` (smallest FAISS index, T4-friendly); the **domain-primary** path is SciNCL (best citation-graph prior). A load-critical constraint applies: **the FAISS index dimension must equal the encoder output dimension** — you cannot mix 384-d and 768-d vectors in one index.

| Role | id | Params | Dim | License | Notes |
|---|---|---|---|---|---|
| **Bi-encoder PRIMARY (lightweight default)** | `BAAI/bge-small-en-v1.5` | 33.4M | **384** | **MIT** | Fastest FAISS index; default trainable base; P08 carry-over |
| **Bi-encoder DOMAIN PRIMARY** | `malteos/scincl` | 109.9M | **768** | **MIT** | SciNCL; citation-neighbourhood contrastive on S2ORC — the closest prior to our supervision signal |
| Bi-encoder DOMAIN alt / ensemble | `allenai/specter2_base` (+ proximity adapter) | bert-base | **768** | **Apache-2.0** | CLS pooling; needs `adapters` lib; proximity adapter = citation-link geometry |
| Bi-encoder 768-d fallback | `BAAI/bge-base-en-v1.5` | 109.5M | **768** | **MIT** | Hot-swaps with SciNCL/SPECTER2 without re-dimensioning the index |
| **Reranker PRIMARY** | `cross-encoder/ms-marco-MiniLM-L6-v2` | 22.7M | — | **Apache-2.0** | Tiny/fast; P08 default reranker base |
| Reranker (SciLit-faithful) | `allenai/scibert_scivocab_uncased` | bert-base | 768 | **NO LICENSE TAG → research-only** | SciLit/HAtten's actual reranker base; do not redistribute |
| Reranker stronger | `BAAI/bge-reranker-base` | 278.0M | — | **MIT** | XLM-RoBERTa CE; L4/A100 |
| Reranker max-quality | `BAAI/bge-reranker-v2-m3` | 567.8M | — | **Apache-2.0** | Multilingual, heavy; A100/H100 only |

> **License hygiene.** The **shippable / redistributable default path is license-clean**: corpus CC0, bi-encoder bases MIT (`bge-*`, `scincl`) or Apache (`specter2_base`), reranker base Apache (`ms-marco-MiniLM-L6-v2`). `scibert_scivocab_uncased` carries **no license tag** and is treated as research-only — prefer SciNCL/SPECTER2 for any redistributable domain-encoder path.

### 1.3 Input encoding

One encoder serves both modes; only the anchor pooling differs (see §2). Section-tag prefixes are applied identically to queries and documents. The citation marker is **masked** so the model cannot cheat off it (HAtten keeps **200 chars around the marker**).

```
LOCAL  anchor = "[CONTEXT] {left_context} {right_context} [TITLE] {citing_title} [ABS] {citing_abstract}"
GLOBAL anchor = "[TITLE] {citing_title} [ABS] {citing_abstract}"
positive doc  = "[TITLE] {cited_title} [ABS] {cited_abstract}"   # abstract truncated ~250 words
```

The marker (`[1]`, `(Smith, 2019)`, …) is normalized to `[CIT]`/`[MASK]` by `ContextParser` (state S0) before embedding.

### 1.4 Versioning identifiers

Each artifact is registered through `models/model_registry.py` and described by a `model_meta.json`. Example pinned versions (see §10):

- Retriever: `citerec-bge-small-ft@2026-06-20`
- Index: `arxiv2021.v3-bge-small`
- Reranker: `cross-encoder/ms-marco-MiniLM-L6-v2` (or fine-tuned `citerec-reranker-minilm`)

---

## 2. Intended use

### 2.1 Primary intended uses

The system recommends papers to **cite** from a large corpus, in two modes that share one trained encoder (different pooling of the same real citation edges):

| Mode | Anchor | Target | JTBD | API / CLI surface |
|---|---|---|---|---|
| **LOCAL** | a single citation-context sentence/window (marker masked), optionally + citing title/abstract | the **specific cited paper** (usually single ground-truth) | "I wrote a claim — suggest the citation that belongs here." (writing-assistant) | `POST /recommend` with `context`; `citerec recommend --context …` |
| **GLOBAL** | the whole query paper (title + abstract, or pooled chunks) | the **set of papers it should cite** (multi-relevant) | "Given my abstract, what should I be citing that I missed?" (missing-related-work / completeness check) | `POST /recommend` with only title/abstract; `GET /related/{paper_id}` |

Intended users: authors drafting manuscripts (LOCAL), researchers doing related-work and reviewers/editors checking citation completeness (GLOBAL), and literature-discovery tools (GLOBAL "more like this" via `/related`).

The system is a **discovery / recall aid**. It **suggests, never auto-inserts**, always returns a verifiable `paper_id` + snippet, and **abstains** when no confident candidate exists (state S6 / decision D5).

### 2.2 Out-of-scope and prohibited uses

| Out of scope | Why |
|---|---|
| **Auto-inserting citations without human review** | The model surfaces candidates; it cannot verify that a candidate actually supports the claim. A human must confirm. |
| **Citation-intent classification** (background/method/result) | Different task; use `allenai/scicite`-style models. This system recommends *which* paper, not *why* it is cited. |
| **Cite-need / cite-worthiness detection as a standalone product** | Only an optional LOCAL pre-filter; the redistributable path does not depend on the research-only `copenlu/citeworth` (CC-BY-NC-4.0). |
| **Cross-discipline use without re-evaluation** | Training/eval edges are STEM/CS-heavy and English-only (see §6). Humanities, non-English, or non-arXiv venues are unvalidated. |
| **Post-2021 / non-arXiv coverage claims** | The default corpus `gfissore/arxiv-abstracts-2021` ends in 2021 and is arXiv-only. Never claim exhaustiveness. |
| **"Citation laundering"** (citing without reading) | Explicitly discouraged; the UI surfaces snippet + abstract before citing and requires human verification. |
| **Coordinated citation-cartel gaming** | Outputs are suggestions only; raw internal scores are not exposed; query patterns are logged and rate-limited. |
| **Sending unpublished manuscript text to an external LLM by default** | The optional `claude-opus-4-8` brain is **OFF by default**; retrieval/rerank run fully locally. |

---

## 3. Training data

The supervision signal is the **real citation edge** (the positive is the paper actually cited) — strictly stronger than P08's synthetic title→abstract pairs. Three positive streams are mixed; the candidate corpus is separate.

### 3.1 Datasets

| id / config | Role | License | Size / schema |
|---|---|---|---|
| `allenai/scirepeval` cfg **`cite_prediction`** | **GLOBAL train — PRIMARY** (smoke/standard) | **ODC-BY** (benchmark-level; S2ORC/S2AG terms) → **flag research-only for redistribution** | train 676.1K / val 143.7K triplets; cols `query`/`pos`/`neg`, each `{doc_id,title,abstract,sha,corpus_id}`; `neg` = pre-mined hard negative |
| `allenai/scirepeval` cfg `cite_prediction_new` | GLOBAL train — SCALE | **ODC-BY** | train **6.2M** / val 176.4K graded triplets (~14.3 GB); `neg.score ∈ {-1,0,1}` |
| `saier/unarXive_citrec` | **LOCAL train+eval — PRIMARY** | **CC-BY-SA-4.0** | train 1.9M / val 225.3K / test 225.1K paragraphs; cols `_id,text,marker,marker_offsets,label (OpenAlex id)`; CS-only; **target is an OpenAlex id → hydrate title+abstract via OpenAlex / corpus join** |
| `gfissore/arxiv-abstracts-2021` | **CORPUS (candidate pool) + offline base + GLOBAL eval** | **CC0-1.0** | ~2.0M papers; metadata only — **NO citation edges** |
| `sentence-transformers/specter` cfg `triplet` | GLOBAL train — drop-in smoke-test triplets | **UNVERIFIED-LICENSE** (SPECTER/SciDocs-derived) → research-only | 684.1K triplets (anchor/positive/negative = titles) |

> **Honest data note.** `gfissore/arxiv-abstracts-2021` has **no citation edges** — it is only the candidate pool / offline base. Real supervision comes from **scirepeval** (GLOBAL) and **unarXive_citrec** (LOCAL), both of which bundle the candidate text so training never depends on the arxiv corpus. For arxiv-anchored LOCAL pairs (no permissive ready-made set), pairs are **synthesized and clearly labelled as weak / warm-up supervision**, and evaluated only on real held-out edges.

### 3.2 Pair / triplet construction (`data/citation_pairs.py`)

Three positive streams (`data/citation_pairs.py`):

1. **Real GLOBAL pairs** — `scirepeval cite_prediction` `(query, pos, neg)` drops straight into MNRL with zero preprocessing (paper→paper supervision + a pre-mined hard negative).
2. **Real LOCAL pairs** — `unarXive_citrec` `(context paragraph → cited paper)`; the OpenAlex `label` id is hydrated to title+abstract. The **only verified permissive HF source of true (context → cited) pairs**.
3. **Mined / synthetic weak positives** — for arxiv-anchored LOCAL contexts: take a citing abstract's sentence most similar (BM25/embedding) to a real scirepeval cited neighbour, mask the marker, use the cited paper as a **pseudo-positive** (lower weight, warm-up only).

**Hard negatives (SciLit-style, the key ingredient):**
- **Round 0:** the `neg` already in `cite_prediction` + BM25 top-K over the corpus **minus the gold**.
- **Round 1+ (iterative refresh):** after epoch 1, re-embed the corpus with the current checkpoint, prefetch top-K (K≈50–100) per anchor, **remove gold and any other true citations of the anchor** (false-negative scrub — co-citations are the dangerous case), sample the rest. This is HAtten's train→re-embed→re-prefetch loop and the biggest quality jump.
- With MNRL: in-batch negatives + **1 explicit mined hard negative per anchor**; `BatchSamplers.NO_DUPLICATES` so a true positive never appears as another row's in-batch negative.

**Dataset object:** `datasets.Dataset` with columns `["anchor","positive","negative"]` (triplet) or `["anchor","positive"]` (pairs; in-batch negatives only).

**Split discipline:** split by **citing-paper, not by edge** (or by time) — no paper in val/test may appear in any train pair. The candidate pool at eval = full corpus minus the citing paper and its versions.

---

## 4. Training procedure & hyperparameters

### 4.1 Bi-encoder (`training/train_retriever.py`)

```python
from sentence_transformers import (
    SentenceTransformer, SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.losses import MultipleNegativesRankingLoss   # CachedMNRL for low VRAM
from sentence_transformers.training_args import BatchSamplers
from sentence_transformers.evaluation import InformationRetrievalEvaluator

model = SentenceTransformer("BAAI/bge-small-en-v1.5")   # MIT, 384d; or malteos/scincl / specter2_base (768d)
loss  = MultipleNegativesRankingLoss(model, scale=20.0, similarity_fct="cos_sim")

args = SentenceTransformerTrainingArguments(
    output_dir="p09-citerec-biencoder-bge-small",
    num_train_epochs=2,                       # 1–3; 2 = sweet spot for ~0.7M+ triplets
    learning_rate=2e-5,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    weight_decay=0.01,
    max_grad_norm=1.0,
    per_device_train_batch_size=128,          # see GPU table; bigger = more in-batch negatives
    per_device_eval_batch_size=256,
    gradient_accumulation_steps=1,            # grad-accum does NOT add in-batch negatives; use CachedMNRL
    bf16=True,                                # H100/A100/L4 (Ampere+); fp16=True on T4
    tf32=True,                                # H100/A100 matmul speedup; harmless elsewhere
    batch_sampler=BatchSamplers.NO_DUPLICATES,   # MNRL-critical
    eval_strategy="steps", eval_steps=500,
    save_strategy="steps", save_steps=500, save_total_limit=2,
    logging_steps=100,
    load_best_model_at_end=True,
    metric_for_best_model="eval_citerec-val_cosine_ndcg@10",   # see GOTCHA below
    greater_is_better=True,
    dataloader_num_workers=4, seed=42,
)
```

The `InformationRetrievalEvaluator` is configured with `name="citerec-val"` and `accuracy_at_k=[1,5,10]`, `precision_recall_at_k=[5,10,20,50]`, `map_at_k=[10]`, `ndcg_at_k=[10]`, `mrr_at_k=[10]`.

> **Metric-key GOTCHA.** `metric_for_best_model` must equal `eval_` + evaluator `name=` + `_` + metric, i.e. `eval_citerec-val_cosine_ndcg@10`. Writing `"ndcg@10"` silently breaks `load_best_model_at_end` (`KeyError`). **Select by an IR metric (nDCG@10 / Recall@K / MRR), never `eval_loss`** — MNRL loss keeps dropping while retrieval quality plateaus/overfits.

> **Low-VRAM path.** With MNRL, batch size *is* the negative count and `gradient_accumulation_steps` does **not** increase in-batch negatives. On small GPUs, swap to `CachedMultipleNegativesRankingLoss` with `mini_batch_size=16–32` (GradCache simulates 256–512 while only the mini-batch is in memory). This is the T4/L4 path.

#### Hyperparameter summary

| Hyperparameter | Value |
|---|---|
| Base | `bge-small-en-v1.5` (default) / `scincl` / `specter2_base` |
| Loss | MNRL, `scale=20.0`, `cos_sim` (CachedMNRL on low VRAM) |
| Epochs | 2 (bi-encoder); 1–3 range |
| LR / schedule | `2e-5`, cosine, `warmup_ratio=0.1` |
| Weight decay / grad clip | `0.01` / `1.0` |
| Batch sampler | `NO_DUPLICATES` (mandatory) |
| Precision | bf16 + tf32 (Ampere+), fp16 (T4) |
| Max positive length | abstract truncated ~250 words |
| Model selection | best `eval_citerec-val_cosine_ndcg@10` |
| Seed | 42 |

### 4.2 GPU profiles (676K `cite_prediction`, bge-small 33M/384d, seq 256, ~2 epochs)

| GPU (VRAM) | Loss / strategy | `train_batch_size` | grad-accum | Precision | Effective neg pool | Throughput | ~Time/2ep |
|---|---|---|---|---|---|---|---|
| **H100 80GB** | MNRL | 256 (try 384) | 1 | bf16+tf32 | ~256–384 | ~3.5–4.5k ex/s | **~10–15 min** |
| **A100 40/80GB** | MNRL | 128 (160 on 80GB) | 1 | bf16+tf32 | ~128–160 | ~2–3k ex/s | ~20–30 min |
| **L4 24GB** | MNRL (or CachedMNRL) | 64 | 1 (or 2) | bf16 | ~64 (more via Cached) | ~0.8–1.2k ex/s | ~45–70 min |
| **T4 16GB** | **CachedMNRL** `mini_batch_size=16` | 32 (logical 256) | n/a | **fp16** | ~256 (cached) | ~0.3–0.5k ex/s | ~2–3.5 h |

**Auto-adapt rule:** detect `torch.cuda.get_device_name()` → `bf16=True, tf32=True` on Ampere+, `fp16=True` on T4; pick batch from the table; switch to CachedMNRL when VRAM < 24 GB or on OOM. For 110M bases (`scincl`/`specter2_base`) roughly **halve every batch**.

### 4.3 Cross-encoder reranker (`training/train_reranker.py`)

Trained **after** the prefetcher so its hard negatives are realistic (SciLit: triplets from prefetcher top-2000).

```python
from sentence_transformers.cross_encoder import (
    CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments,
)
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", num_labels=1)   # Apache
# Pairs: (anchor_context, candidate_title_abstract), label 1.0 gold-cited / 0.0 hard-neg
# Gold = actual cited paper(s); negatives = prefetcher top-100 minus gold, ~4–8 per positive.

ce_args = CrossEncoderTrainingArguments(
    output_dir="p09-citerec-reranker-minilm",
    num_train_epochs=1,                       # rerankers overfit fast (1–2)
    per_device_train_batch_size=64,
    learning_rate=2e-5, warmup_ratio=0.1, bf16=True, tf32=True,
    eval_strategy="steps", eval_steps=500, save_steps=500,
    load_best_model_at_end=True,
    metric_for_best_model="eval_citerec-rerank_ndcg@10",   # same name= prefix gotcha
    greater_is_better=True,
)
```

Binary BCE is the robust default (optionally graded: 1.0 directly-cited / 0.5 co-cited / 0.0 random). The reranker trains ~2–3× faster per example than the bi-encoder (no corpus-embedding pass). For a SciLit-faithful variant, swap the base to `allenai/scibert_scivocab_uncased` (research-only license).

**Inference composition (SciLit Prefetch + Rerank):** bi-encoder + FAISS prefetch top-200 → RRF with BM25 (`k=60`) → gated CE rerank to top-10 (LOCAL `Kr=100`, GLOBAL `Kr=50`).

### 4.4 Anti-overfitting checklist

- Scale + diversity beat epochs (≥0.5–1M triplets across many arXiv categories).
- 1–2 epochs bi-encoder, 1 reranker; watch the IR metric for the early peak.
- `BatchSamplers.NO_DUPLICATES` (mandatory with MNRL).
- Hard dedup; no train/val leakage at the **paper** level.
- False-negative scrub when mining hard negatives (exclude the anchor's actual citations).
- Evaluate by IR metric, not loss; `load_best_model_at_end` on that metric.
- Mild positive truncation (~250 words).
- Validate cross-domain (hold out a few categories entirely).

---

## 5. Evaluation

### 5.1 Protocol (`training/metrics.py`, `training/evaluate.py`)

Build the paper graph; for citing paper P with reference set R(P):

- **LOCAL:** per in-text marker, query = masked citation context (+ optional title/abstract); relevant = the specific paper cited there (usually single-gold → **Recall@K = Hits@K**). Held-out source: `saier/unarXive_citrec` test split; canonical ACL-200/RefSeer/arXiv (research-use, from the nianlonggu GitHub repos) as cross-checks.
- **GLOBAL:** query = citing paper (title+abstract); relevant set = all of R(P) in corpus (multi-relevant). Held-out source: `BeIR/scidocs` + `BeIR/scidocs-qrels`; `mteb/scidocs-reranking`; `scirepeval scidocs_view_cite_read`.

Split by time or paper (no test edge in training pairs). Candidate pool = full corpus minus citing paper & versions. Out-of-snapshot targets are dropped from gold (counted as coverage loss).

### 5.2 Metrics

- **Recall@K (= Hits@K)**, K ∈ {5,10,20,50,100,200,500,1000,2000} — **headline**. Report prefetch-stage Recall@{large K} and end-to-end (post-rerank) Recall@{small K} separately.
- **MRR** — primary ranking quality, second headline.
- **MAP@K** — GLOBAL multi-relevant ordering (added over P08's metric set).
- **nDCG@K** — graded / position-aware (co-citation weighting).
- `timings_ms` per row — read quality against rerank latency cost (prefetch single-digit ms; gated rerank ~70 ms / 200 pairs on GPU).

### 5.3 Baselines (ablation)

1. **BM25** prefetch (lexical, no training).
2. **Zero-shot dense:** un-fine-tuned `bge-small`, `specter2_base`, `scincl`.
3. **RRF fusion** of BM25 + zero-shot dense.
4. **Ablation — prefetch-only vs prefetch+rerank** (our fine-tuned bi-encoder ± `ms-marco-MiniLM-L6-v2`) — the central SciLit claim.

### 5.4 Results tables (to be populated)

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

> **Reference targets** from HAtten/SciLit (different corpora — sanity only, not directly comparable): ACL-200 MRR 0.531 / R@10 0.779; RefSeer 0.380 / 0.623; arXiv 0.278 / 0.475. SciLit's central claim (the contribution this card demonstrates): adding the reranker lifts e.g. Recall@10 from ~0.28 prefetch-only to ~0.45 reranked.

---

## 6. Limitations & biases

| # | Limitation / bias | Why it matters | Mitigation in `citerec` |
|---|---|---|---|
| 1 | **Popularity / Matthew-effect bias** | dense+BM25 over-rank highly-cited papers → feedback loop burying niche/new work | report citation-count distribution + long-tail coverage; optional popularity-debiasing (down-weight by log citation count); evaluate head vs tail Recall separately |
| 2 | **Self-citation leakage** | GLOBAL trivially returns the citing paper; authors can phrase context to surface own work | `exclude_self` **on by default** at D2 (`KnownCiteFilter`): id match / title cos ≥0.95 + author overlap / same arXiv-base version; cap same-author fraction; log self-recommendation rate |
| 3 | **Coverage & recency** | `arxiv-abstracts-2021` ends 2021, arXiv-only (no post-2021, no non-arXiv venues/books) | display `index_version` + snapshot date; banner "corpus = arXiv through 2021"; blue/green re-embed; never claim exhaustiveness |
| 4 | **Missing-citation false confidence** | a ranked list can be returned even when no good citation exists | **score-threshold abstain** at D5 (`DecideAbstain`): LOCAL `τ_abstain=0.35`, GLOBAL `0.25`, hard floor `τ_hard=0.15`; returns nearest top-3 with `abstained:true` |
| 5 | **Domain / language bias** | arXiv skews STEM/English; SPECTER2/SciNCL CS-heavy → weak for humanities/non-English; `unarXive_citrec` is CS-only | state scope limits; report per-category Recall; do not deploy cross-discipline without re-eval |
| 6 | **Synthetic LOCAL pairs are weak supervision** | arxiv-anchored LOCAL pairs are mined, not gold | labelled synthetic / warm-up only; **evaluated exclusively on real** `unarXive_citrec` / `scidocs` held-out edges |
| 7 | **Score comparability** | scores are only comparable within one `index_version` | `/healthz` blocks embedding/index dim mismatch; blue/green flip validates Recall@K before swap |
| 8 | **Co-citation false negatives** | mining hard negatives can accidentally treat a true co-citation as a negative | false-negative scrub excludes all known citations of the anchor before sampling negatives |

---

## 7. Ethical considerations

- **Suggest, never auto-insert.** The system always returns a verifiable `paper_id` + snippet; a human must confirm that the candidate supports the claim. This guards against "citation laundering" (citing without reading).
- **Abstention over false confidence.** Below the confidence threshold the system abstains rather than forcing a top-k, and surfaces the nearest candidates flagged as low-confidence.
- **Query privacy.** LOCAL context is unpublished manuscript prose. Retrieval and rerank run **fully locally** (no network on the core path). The optional `claude-opus-4-8` brain is **OFF by default**, auto-disabled without `ANTHROPIC_API_KEY`, gated behind per-request consent and a privacy banner; raw context is not logged when the brain is off. The brain may only **propose a value from a closed legal set** at decision points — rules clamp and win on disagreement; it **never sources the citation id** and only polishes phrasing of a stub built over a real `paper_id` (labelled "draft — verify").
- **Anti-gaming.** Outputs are suggestions; raw internal scores are not exposed; query patterns are logged and rate-limited; same-author fraction is capped; diversity constraints discourage citation-cartel manipulation.
- **License hygiene of training edges.** The core path stays permissive. Research-only sources (`scirepeval` ODC-BY for redistribution, `sentence-transformers/specter` unverified license, `scibert_scivocab_uncased` no license, `copenlu/citeworth` CC-BY-NC-4.0) are flagged and kept out of any shippable model artifact.

---

## 8. License

| Component | License | Redistributable? |
|---|---|---|
| **`citerec` model code & this card** | **MIT** | Yes |
| Bi-encoder base — `bge-small` / `bge-base` | **MIT** | Yes |
| Bi-encoder base — `malteos/scincl` | **MIT** | Yes |
| Bi-encoder base — `specter2_base` | **Apache-2.0** | Yes |
| Reranker base — `ms-marco-MiniLM-L6-v2` | **Apache-2.0** | Yes |
| Reranker base — `scibert_scivocab_uncased` | **NO LICENSE TAG** | **No — research-only** |
| Candidate corpus — `arxiv-abstracts-2021` | **CC0-1.0** | Yes |
| Training edges — `scirepeval cite_prediction*` | **ODC-BY** (S2ORC/S2AG terms) | **Research-only flag for redistribution** |
| Training edges — `unarXive_citrec` | **CC-BY-SA-4.0** | Yes (share-alike) |
| Training triplets — `sentence-transformers/specter` | **UNVERIFIED** | **No — research-only** |

> **Net:** the **default shippable checkpoint** (bge-small or SciNCL bi-encoder + ms-marco-MiniLM reranker, served over the CC0 arxiv corpus) is license-clean. A model trained **only** on the research-only edges (e.g. for the SciLit-faithful SciBERT-CE variant) inherits a **research-only** flag and must not be redistributed as a product artifact.

---

## 9. Reproducibility & how to train

```
# 1. Build citation edges (real + mined hard negatives)
python -m citerec.data.citation_pairs --scirepeval cite_prediction --local unarXive_citrec --out ./pairs

# 2. Fine-tune the bi-encoder (GPU-adaptive MNRL)
python -m citerec.training.train_retriever --base BAAI/bge-small-en-v1.5 --pairs ./pairs --epochs 2

# 3. Build FAISS + BM25 indices over the arxiv corpus
citerec index build --corpus gfissore/arxiv-abstracts-2021 --index hnsw --out ./index

# 4. (optional) Fine-tune the reranker on prefetcher top-K triplets
python -m citerec.training.train_reranker --base cross-encoder/ms-marco-MiniLM-L6-v2 --epochs 1

# 5. Evaluate (Recall@K / MRR / MAP@K / nDCG@K)
python -m citerec.training.evaluate --eval unarXive_citrec,BeIR/scidocs
```

Determinism: `seed=42`; `load_best_model_at_end` on the IR metric; corpus snapshot date and git SHA recorded in `GET /version`.

---

## 10. Versioning & registry

Every artifact is tracked through `models/model_registry.py`, which emits a `model_meta.json` per checkpoint and the `model_version{}` block surfaced by `GET /version` and `GET /healthz`.

**`model_meta.json` (illustrative):**

```jsonc
{
  "artifact": "citerec-biencoder",
  "model_version": "citerec-bge-small-ft@2026-06-20",
  "base_model": "BAAI/bge-small-en-v1.5",
  "base_license": "MIT",
  "embedding_dim": 384,
  "loss": "MultipleNegativesRankingLoss",
  "train_data": ["allenai/scirepeval:cite_prediction", "saier/unarXive_citrec"],
  "train_data_flags": {"redistributable": false, "reason": "scirepeval ODC-BY research-only"},
  "epochs": 2, "lr": 2e-5, "batch_size": 128, "seed": 42,
  "best_metric": {"eval_citerec-val_cosine_ndcg@10": null},
  "index_version": "arxiv2021.v3-bge-small",
  "corpus": "gfissore/arxiv-abstracts-2021", "corpus_license": "CC0-1.0",
  "reranker": "cross-encoder/ms-marco-MiniLM-L6-v2",
  "git_sha": null, "build_time": null
}
```

**Served `model_version{}` block:**

```jsonc
"model_version": {
  "retriever": "citerec-bge-small-ft@2026-06-20",
  "reranker": "cross-encoder/ms-marco-MiniLM-L6-v2",
  "brain": "claude-opus-4-8"
}
```

**Compatibility rule:** scores are comparable **only within one `index_version`**. A re-embed produces a new `index_version`, validates Recall@K on held-out eval, and is flipped atomically (blue/green); `/healthz` refuses to serve on embedding-dim ≠ index-dim mismatch.

---

*Model card v1.0 — P09 Citation Recommendation System. Maintained by Le Dinh Minh Quan (23127460). HF ids verified 2026-06-26.*
