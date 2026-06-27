# P09 — Citation Recommendation System — Problem Definition Document

> **Section I.2 — Problem Definition.** Course: *NLP in Industry* (final assignment). Author: Le Dinh Minh Quan (student 23127460). Project: **P09 — Citation Recommendation System** (package `citerec`). Reference design: **SciLit** (Gu et al., ACL 2023 demo, [arXiv:2306.03535](https://arxiv.org/abs/2306.03535)) and **Local Citation Recommendation with HAtten** (Gu et al., ECIR 2022, [arXiv:2112.01206](https://arxiv.org/abs/2112.01206)).

---

## 1. Business context & motivation

Scholarly output grows faster than any researcher can track. A scientist drafting a manuscript, a reviewer assessing one, or a student starting a literature review all face the same recurring, costly task: **finding the right paper to cite for a specific claim, and making sure no obvious prior work is missing.** Doing this well requires reading widely and remembering precisely; doing it by keyword search is slow and brittle, because the *phrasing* of a claim rarely matches the *title or abstract* of the paper that supports it.

The cost of getting this wrong is real and asymmetric:

- **Authors** lose hours hunting for half-remembered references and still submit papers with gaps in their related work — gaps that reviewers penalize.
- **Reviewers and editors** must judge completeness of a reference list with no tool support, relying on personal recall of the field.
- **Newcomers** to a subfield cannot reliably identify the seminal works they are expected to cite, slowing onboarding into research.

P09 targets exactly this workflow. Given **(a)** a *citation context* — a sentence or passage in a manuscript where a citation marker belongs (optionally accompanied by the citing paper's title/abstract) — or **(b)** a *whole query paper*, the system **recommends papers to cite** from a large corpus. It does so with a two-stage **prefetch → rerank** pipeline (SciLit's architecture), implemented in the `citerec` package: a dense bi-encoder (`BAAI/bge-small-en-v1.5`, MIT) plus BM25 (`rank_bm25`) fused by Reciprocal Rank Fusion, then a **gated** cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L6-v2`, Apache-2.0), followed by a self-citation/duplicate filter and a score-threshold **abstain** gate. The system **suggests, never auto-inserts** — every recommendation carries a verifiable `paper_id` and snippet for the human to confirm.

The candidate corpus is `gfissore/arxiv-abstracts-2021` (**CC0-1.0**, ~2.0M papers). An offline seed corpus of ~46 NLP papers with hand-set citation edges (`data/samples.py` → `seed_corpus.jsonl`) lets the package import and run end-to-end with only numpy/pandas/scikit-learn — no GPU, no network.

---

## 2. Target users & stakeholders

| Stakeholder | Relationship to system | What they care about |
|---|---|---|
| **Author drafting a manuscript** | Primary user — issues LOCAL queries while writing | The single citation that belongs at *this* sentence; speed; not having to leave the editor |
| **Researcher / lit-review writer** | Primary user — issues GLOBAL queries from an abstract | Missing related work; coverage of the field; "what should I be citing that I missed?" |
| **Reviewer / editor** | Secondary user — completeness audits | Whether a submission's reference list is complete; obvious absent citations |
| **Student / newcomer** | Secondary user — discovery | The seminal/canonical papers of an unfamiliar subfield |
| **System owner / deployer** | Operator | Latency, abstention quality, popularity-bias and self-citation safeguards, license hygiene |
| **Cited authors / the field** | Affected non-users | Fair exposure (Matthew-effect / citation-cartel risk), no gaming of recommendations |

### Jobs-to-be-done

| User | Job-to-be-done | Mode | Endpoint / entry point |
|---|---|---|---|
| Author drafting a manuscript | *"I wrote a claim — suggest the citation that belongs here."* (writing-assistant) | **LOCAL** | `POST /recommend` with `context` |
| Researcher doing related-work | *"Given my abstract, what should I be citing that I missed?"* (missing-related-work) | **GLOBAL** | `POST /recommend` with title+abstract |
| Reviewer / editor | *"Is this paper's reference list complete? What obvious citations are absent?"* (completeness check) | **GLOBAL** | `POST /recommend` (+ `exclude_self`) |
| Lit-review / discovery | *"More papers like this one."* (paper → neighbors) | **GLOBAL** | `GET /related/{paper_id}` |
| Cite-need gate *(optional)* | *"Does this sentence even need a citation before I recommend?"* | **LOCAL** pre-filter | internal pre-filter |

---

## 3. Problem statement

The system supports two retrieval modes served by **one trained encoder** (the same citation edges, pooled differently). Both reduce to the same formal task: rank corpus papers by their probability of being a correct citation for the query, then truncate or abstain.

### LOCAL — fine-grained, single-target
**Anchor:** a single citation-context sentence/window (the text around an in-text marker), with the cited-paper information masked, optionally combined with the citing paper's title and abstract. The HAtten convention keeps **~200 characters around the marker**; the marker itself (`[1]`, `(Smith, 2019)`) is replaced with a `[CIT]`/`[MASK]` token so the model cannot cheat.

> `anchor = "[CONTEXT] {left_context} {right_context} [TITLE] {citing_title} [ABS] {citing_abstract}"`

**Target:** the **specific paper** cited at that marker — usually a single ground-truth, so **Recall@K = Hits@K**.

### GLOBAL — coarse, multi-target
**Anchor:** the whole query paper (title + abstract, or pooled chunks); no context sentence.

> `anchor = "[TITLE] {citing_title} [ABS] {citing_abstract}"`

**Target:** the **set** of papers the query should cite — *multi-relevant*, so ordering quality matters (MAP@K, nDCG@K).

In both modes the candidate text is `"[TITLE] {cited_title} [ABS] {cited_abstract}"` (abstract truncated ~250 words), the candidate pool is the full corpus **minus** the citing paper and its versions, and the FSM (`agent/cite_agent.py`) routes mode automatically at decision **D1**: `has_local_context AND len(local_context.split()) ≤ τ_ctx (60 words / 200 chars)` → LOCAL, else GLOBAL, with MIXED only when both a context sentence and an abstract are present.

---

## 4. Why NLP is required

The core difficulty is that **the language of a claim does not match the language of its evidence.** A sentence like *"transformer rerankers improve precision but are too slow for inference"* should surface *Attention Is All You Need* (`arxiv:1706.03762`) — a paper whose title and abstract share almost no surface tokens with the query. Lexical search (BM25 alone) systematically misses such cases.

NLP is required to bridge this gap through **semantic citation matching**:

1. **Dense semantic retrieval.** A bi-encoder maps context and candidate into a shared vector space where *cited-together* and *should-be-cited* relationships are geometrically close — capturing paraphrase, synonymy, and conceptual relatedness that keyword overlap cannot.
2. **Supervision from the citation graph itself.** The trainable core is a **context → cited-paper** bi-encoder fine-tuned with `MultipleNegativesRankingLoss` on **real citation edges** (`allenai/scirepeval` config `cite_prediction`, 676.1K triplets; the positive is the paper actually cited). This is stronger supervision than synthetic title→abstract pairs, and is the central contribution to demonstrate: fine-tuning on real edges beats zero-shot `bge-small`/`SciNCL`/`SPECTER2`, and adding the cross-encoder reranker lifts it further (SciLit's claim: e.g. Recall@10 ~0.28 prefetch-only → ~0.45 reranked).
3. **Cross-encoder reranking.** A `(context, candidate)` cross-encoder reads both texts jointly, modeling fine-grained interactions a bi-encoder cannot, to reorder ambiguous prefetch results.
4. **Hybrid lexical + dense fusion (RRF, k=60).** Lexical signal still helps for exact term matches; fusing it with dense recall hedges each method's failure mode.

Keyword search cannot rank by *citation worthiness*, cannot generalize across phrasings, and cannot abstain with calibrated confidence. Each of these capabilities is an NLP problem.

---

## 5. Success metrics

Metrics are split into **business** outcomes (does the tool help real users?) and **technical** retrieval quality (does the model rank correctly?). Technical metrics are evaluated on held-out citation edges; the candidate pool excludes the citing paper and its versions, and out-of-snapshot gold targets are dropped (counted as coverage loss).

### Business metrics

| Metric | Definition | Target / direction |
|---|---|---|
| **Suggestion acceptance rate** | % of recommended citations a user keeps/inserts | proxy: top-1 / top-5 click-through; higher is better |
| **Time-to-find-citation** | median seconds from query to accepted citation | lower than the manual-search baseline |
| **Coverage of recall** | % of a paper's true references surfaced in top-K | higher is better (drives the completeness-check job) |
| **Trust / abstention quality** | % of "no confident citation" responses that were *correct* to abstain | high — no false confidence; abstain rather than force a wrong top-K |

Abstention quality is a first-class business metric because the system **always could** return a ranked list; the value is in *declining* when no good citation exists. The abstain gate (decision **D5**) fires when `best < τ_abstain` (LOCAL 0.35, GLOBAL 0.25), returning `{abstained: true, reason, nearest: top3}` rather than a falsely confident recommendation. A hard floor `τ_hard = 0.15` prevents the optional LLM brain from un-abstaining below it.

### Technical metrics

| Metric | Definition / scope | Role |
|---|---|---|
| **Recall@K (= Hits@K)** | K ∈ {5, 10, 20, 50, 100, 200, 500, 1000, 2000}; report prefetch-stage Recall@large-K and end-to-end (post-rerank) Recall@small-K separately | **Headline** metric (SciLit / Gu et al.) |
| **MRR** | mean reciprocal rank of the first/only cited paper | **Second headline** (ranking quality) |
| **MAP@K** | mean average precision — GLOBAL multi-relevant ordering quality | GLOBAL primary |
| **nDCG@K** | graded / position-aware (co-citation weighting) | graded ranking quality |
| **Latency** | p50/p95 `total_ms`; prefetch single-digit ms, gated rerank ~70 ms / 200 pairs (GPU) | serving SLO — read quality against latency cost |

**Reference targets** (HAtten/SciLit, for sanity only — different corpus): ACL-200 MRR 0.531 / R@10 0.779; RefSeer 0.380 / 0.623; arXiv 0.278 / 0.475.

**Evaluation sources.** LOCAL: `saier/unarXive_citrec` (CC-BY-SA-4.0) test split; canonical ACL-200/RefSeer/arXiv as research-use cross-checks. GLOBAL: `BeIR/scidocs` + `BeIR/scidocs-qrels` (CC-BY-SA-4.0), `mteb/scidocs-reranking`, and `allenai/scirepeval` config `scidocs_view_cite_read`. Splits are by **time or paper** (no test edge appears in any training pair).

> **License hygiene note.** The shippable/default path stays permissive: corpus `gfissore/arxiv-abstracts-2021` (CC0), `BAAI/bge-small-en-v1.5` (MIT), `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache-2.0), `malteos/scincl` (MIT), `allenai/specter2_base` (Apache-2.0). The citation-supervision set `allenai/scirepeval` (ODC-BY, S2ORC/S2AG terms) and `allenai/scibert_scivocab_uncased` (no license tag) are flagged **research-only** and kept out of any redistributable artifact.
