# P09 — Citation Recommendation System — Slide Deck Outline

> **Document type:** Slide Deck Outline (Section II.3) — the content plan that the auto-generated `slides.pptx` follows.
> **Project:** P09 — Citation Recommendation System (`citerec`), an NLP-in-Industry final assignment.
> **Author:** Le Dinh Minh Quan — student **23127460**.
> **Source of truth:** `docs/DESIGN_BRIEF.md` (verified HF ids, prefetch→rerank architecture, agent FSM D1–D5, deployment, metrics, ethics).
> **Reference design:** SciLit (ACL 2023 demo, [arXiv:2306.03535](https://arxiv.org/abs/2306.03535)) + Local Citation Recommendation w/ HAtten (ECIR 2022, [arXiv:2112.01206](https://arxiv.org/abs/2112.01206)).

This deck is **~12 slides**. Each section below gives the exact slide title, 3–6 concise bullet points (the on-slide text), and a suggested visual. Speaker-note hints appear as indented italics where useful. The deck is intentionally aligned to the live `citerec` package: prefetch (dense `bge-small` + BM25 + RRF) → gated cross-encoder rerank → self-citation/duplicate filter → abstain gate, in **LOCAL** and **GLOBAL** modes.

---

## Slide 1 — Title & Team

**Title:** P09 — Citation Recommendation System: "Suggest the citation that belongs here"

- **Project:** `citerec` — a SciLit-style prefetch→rerank citation recommender (LOCAL context-aware + GLOBAL paper-level).
- **Author:** Le Dinh Minh Quan — student **23127460**.
- **Course:** NLP in Industry — Final Assignment (Project P09).
- **One-liner:** Given a manuscript sentence (or a whole paper), recommend papers to cite from a ~2M-paper arXiv corpus.
- **Reference systems:** SciLit (ACL 2023) + HAtten Local Citation Recommendation (ECIR 2022).

*Suggested visual:* Clean title slide — project name, a small inline diagram glyph (sentence with a `[CITATION]` marker → ranked paper cards), course/author/student-id footer.

---

## Slide 2 — Business Problem & Motivation

**Title:** The Problem: Finding the Right Citation Is Slow, Incomplete, and Easy to Get Wrong

- **The pain:** authors waste time hunting for the right reference; related-work sections miss papers; reviewers can't easily check reference completeness.
- **What the system does:** given (a) a **citation context** (a sentence where a `[CITATION]` marker belongs) or (b) a **whole query paper** (title + abstract), recommend papers to cite.
- **Users & jobs-to-be-done:** author drafting a claim (writing assistant), researcher checking missing related work, reviewer/editor checking citation completeness, lit-review discovery ("more papers like this").
- **Business metrics:** suggestion acceptance rate (top-1/top-5 click-through), time-to-find-citation, coverage of recall (% of true references surfaced), trust/abstention quality.
- **Why it matters now:** scientific literature grows faster than any human can track; recall — not precision alone — is the bottleneck.

*Suggested visual:* 2-column "Before vs After" panel — left: researcher manually searching; right: the assistant returning ranked, verifiable suggestions. Add a small table of the four user personas → mode (LOCAL/GLOBAL).

| User | Job-to-be-done | Mode |
|---|---|---|
| Author drafting a manuscript | "Suggest the citation that belongs here" | LOCAL |
| Researcher (related-work) | "What should I be citing that I missed?" | GLOBAL |
| Reviewer / editor | "Is this reference list complete?" | GLOBAL |
| Discovery tool | "More papers like this one" | GLOBAL (`/related`) |

---

## Slide 3 — Proposed NLP Solution (Prefetch → Rerank)

**Title:** The Solution: Two-Stage Prefetch → Rerank on Real Citation Edges

- **Stage 1 — Prefetch (fast, always on):** dense retrieval (`BAAI/bge-small-en-v1.5`, 384-d, FAISS) ∥ lexical BM25 (`rank_bm25`), fused with **Reciprocal Rank Fusion (k=60)** → top-N pool.
- **Stage 2 — Rerank (gated, precise):** cross-encoder `cross-encoder/ms-marco-MiniLM-L6-v2` re-scores top-Kr `(context, candidate)` pairs only when the result is ambiguous.
- **Filters & safety:** self-citation / duplicate / already-cited filter, then a **score-threshold abstain gate** ("no strong candidate") instead of forcing a top-k.
- **Two modes, one trained encoder:** **LOCAL** = masked citation-context sentence → the specific cited paper; **GLOBAL** = whole query paper → the set of papers it should cite.
- **The trained core (key contribution):** a **context→cited-paper bi-encoder** fine-tuned on **real citation edges** with `MultipleNegativesRankingLoss` — the citation edge itself is the gold label (stronger supervision than P08's synthetic title→abstract pairs).
- **Central claim to demonstrate:** fine-tuning on real edges beats zero-shot SPECTER2/SciNCL/bge, and adding the cross-encoder lifts it further (SciLit: Recall@10 ≈ 0.28 prefetch-only → ≈ 0.45 reranked).

*Suggested visual:* Horizontal pipeline strip: `Query → [Dense ∥ BM25] → RRF → Filter → (gated) Cross-Encoder → Abstain Gate → Ranked List`. Highlight the fine-tuned bi-encoder block as "trained on real citation edges".

---

## Slide 4 — System Architecture Diagram

**Title:** Architecture: A Deterministic FSM, SciLit Prefetch + Rerank

- **S0 PARSE_CONTEXT:** strip/mask the `[CITATION]` marker → `[CIT]`, trim local context (~200 chars), emit a typed `Query`.
- **S1 DETECT_MODE → S2 PREFETCH:** route LOCAL/GLOBAL/MIXED, then dense + BM25 → RRF (k=60) → top-N pool.
- **S3 FILTER_KNOWN → S4 COVERAGE_GATE:** drop self-cites/dupes/already-cited; widen the pool (N 200→500→1000, ≤2 loops) if coverage is low.
- **S5 RERANK_GATE → S6 DECIDE_ABSTAIN:** gated cross-encoder on top-Kr; abstain when the best score is below threshold.
- **S7 PRESENT:** ranked `recommendations[]` + a rule-based "(Author, Year)" citation stub (+ optional LLM polish).
- **Offline-safe:** all heavy deps lazy-imported; degrades to a pure numpy/pandas/sklearn path (TF-IDF dense, BM25-lite, cosine rerank) with no GPU/network.

*Suggested visual:* The vertical FSM ASCII diagram from the brief, rendered as a clean flow chart with decision diamonds **D1–D5** labelled at S1, S3, S4, S5, S6. Side legend: hot path (FAISS) always on; BM25 + cross-encoder + brain are gated/opt-in.

```
PARSE → DETECT_MODE(D1) → PREFETCH(dense∥BM25→RRF) → FILTER_KNOWN(D2)
      → COVERAGE_GATE(D3, loop≤2) → RERANK_GATE(D4) → DECIDE_ABSTAIN(D5) → PRESENT(+opt D6)
```

---

## Slide 5 — Data Overview

**Title:** Data: A CC0 Corpus + Real Citation Edges for Supervision

- **Candidate corpus / pool:** `gfissore/arxiv-abstracts-2021` — **~2.0M papers, CC0-1.0** (fully permissive). *Note: pure metadata — **no citation edges**; it is the search pool and offline base only.*
- **GLOBAL supervision (primary):** `allenai/scirepeval` cfg `cite_prediction` — 676.1K `(query, pos, neg)` triplets with a pre-mined hard negative (`cite_prediction_new` = 6.2M for scale). License **ODC-BY → research-only for redistribution**.
- **LOCAL supervision (primary):** `saier/unarXive_citrec` — 1.9M context paragraphs → cited-paper OpenAlex id; **CC-BY-SA-4.0** (CS-only; hydrate id → title+abstract via OpenAlex).
- **Evaluation:** `BeIR/scidocs` (+ `BeIR/scidocs-qrels`) and `mteb/scidocs-reranking` for GLOBAL; `unarXive_citrec` test split for LOCAL.
- **Offline seed corpus:** `seed_corpus.jsonl` — ~46 NLP papers with a hand-set citation graph + local-context sentences for zero-network runs and the demo Space.
- **Honesty note:** synthetic arXiv-anchored LOCAL pairs are clearly labelled weak/warm-up supervision; all reported metrics use **real held-out** edges.

*Suggested visual:* Data-flow funnel — three colour-coded streams (CC0 corpus, ODC-BY scirepeval edges, CC-BY-SA unarXive LOCAL pairs) merging into the trained bi-encoder, with a small license badge on each. Mark research-only sources in amber.

---

## Slide 6 — Model & Evaluation Results (Baselines)

**Title:** Results: Fine-Tuning on Citation Edges, Then Reranking, Each Add Lift

- **Headline metrics:** **Recall@K (= Hits@K)** across K ∈ {5,10,20,50,100,...} and **MRR**; plus MAP@K and nDCG@K for GLOBAL multi-relevant ordering.
- **Baselines:** (1) BM25 lexical, (2) zero-shot dense (`bge-small` / `specter2_base` / `scincl`), (3) BM25+dense RRF, (4) **ablation: prefetch-only vs prefetch+rerank** (our fine-tuned bi-encoder ± `ms-marco-MiniLM-L6-v2`).
- **Expected story:** fine-tuned bi-encoder > zero-shot dense > BM25; + cross-encoder rerank > prefetch-only (the central SciLit claim).
- **Latency read alongside quality:** prefetch single-digit ms (FAISS); gated rerank ~70 ms / 200 pairs (GPU); brain adds seconds (opt-in only).
- **Reference targets (sanity, different corpus):** HAtten/SciLit — ACL-200 MRR 0.531 / R@10 0.779; RefSeer 0.380 / 0.623; arXiv 0.278 / 0.475.

*Suggested visual:* The LOCAL baseline table (skeleton below) as the main slide object, plus a small bar showing the prefetch-only → +rerank Recall@10 lift. Fill cells from the eval run.

| System | Stage | R@5 | R@10 | R@20 | R@50 | R@100 | MRR |
|---|---|---|---|---|---|---|---|
| BM25 | prefetch | | | | | | |
| bge-small (zero-shot) | prefetch | | | | | | |
| SPECTER2 (zero-shot) | prefetch | | | | | | |
| SciNCL (zero-shot) | prefetch | | | | | | |
| BM25+dense RRF | prefetch | | | | | | |
| **bge-small fine-tuned (ours)** | prefetch | | | | | | |
| **ours + cross-encoder rerank** | prefetch+rerank | | | | | | |

---

## Slide 7 — Agentic AI Component (Decisions D1–D5)

**Title:** Agentic Layer: Five Rule-Governed Decisions Over the Model's Own Output

- **D1 — DETECT_MODE (S1):** short local context (≤60 words / 200 chars) + marker present → **LOCAL**; only title/abstract → **GLOBAL**; both → MIXED.
- **D2 — FILTER_KNOWN (S3):** drop self-cites (id / title cos ≥0.95 + author overlap / same arXiv-base version) and already-cited ids; dedup by (title, authors).
- **D3 — COVERAGE_GATE (S4):** if `rrf_top1 < 0.40 OR pool < 30 OR overlap_frac < 0.15` → **WIDEN** (N 200→500→1000, ≤3 expansion keywords), loop ≤ 2.
- **D4 — RERANK_GATE (S5):** if `margin < 0.05 OR pool > 100` (ambiguous) → run cross-encoder on top-Kr (LOCAL Kr=100, GLOBAL Kr=50); else keep RRF order.
- **D5 — DECIDE_ABSTAIN (S6):** if best score < τ_abstain (LOCAL 0.35, GLOBAL 0.25) → **abstain** with nearest top-3; hard floor τ_hard=0.15.
- **Brain = bounded, opt-in:** optional `claude-opus-4-8` may only **propose a value from a closed legal set**; rules clamp to bounds and win on disagreement; every transition logged to `ToolTrace`.

*Suggested visual:* Decision-table card (D1–D5: state · predicate/threshold · rule branch · what the brain may propose). Optional callout of the worked example: ambiguous margin 0.03 → rerank ON → lifts `arxiv:1706.03762` (Attention Is All You Need) to 0.8123.

---

## Slide 8 — Deployment Overview

**Title:** Deployment: One FastAPI Process, Gradio UI, CLI, Docker / HF Space

- **API:** `POST /recommend` (LOCAL/GLOBAL/auto, top_k, rerank/brain/exclude_self toggles) returns `candidates[]` + `citation_sentence_stub` + `decisions{}` + `timings_ms{}` + `index_version`/`model_version`.
- **Supporting endpoints:** `GET /healthz` (refuses to serve on **embedding-dim ≠ index-dim** mismatch), `GET /version`, `GET /related/{paper_id}` (GLOBAL "more like this").
- **Gradio UI:** Input A = manuscript paragraph with `[CITATION]` → ranked table + stub; Input B = title+abstract → suggested reference list; "Why this paper?" expander shows `decisions{}` + `timings_ms`; **privacy banner** for the brain.
- **CLI `citerec`:** `recommend`, `related`, `index build`, `serve`.
- **Docker + HF Space (Docker SDK):** multi-stage Dockerfile (CPU `faiss-cpu` default), a small baked demo index so the Space boots without 2M papers; **brain auto-disables** without `ANTHROPIC_API_KEY`.
- **Scale & versioning:** FAISS IVF/HNSW (`nprobe`/PQ) over ~2M vectors; category/year shards; **blue/green re-embed** under a new `index_version` with atomic flip.

*Suggested visual:* Deployment box diagram — client → FastAPI (`/recommend`, `/healthz`, `/version`, `/related`) → engine (FAISS + BM25 + CE) → optional brain; side rail with Gradio UI, CLI, and the Docker/HF-Space container. Show a sample `timings_ms` strip (`embed 9 · faiss 4 · bm25 6 · rrf 1 · rerank 71 · total 93`).

---

## Slide 9 — Ethics, Privacy & Risks

**Title:** Ethics & Risk: Suggest, Never Auto-Insert — and Abstain When Unsure

- **Popularity / Matthew-effect bias:** dense+BM25 over-rank highly-cited papers → report head-vs-tail Recall, offer log-citation-count debiasing.
- **Self-citation & cartel gaming:** `exclude_self` **on by default** (id / near-dup title / same arXiv-base version); cap same-author fraction; rate-limit; don't expose raw internal scores.
- **Coverage & recency:** corpus ends 2021, arXiv-only — banner "corpus = arXiv through 2021"; display `index_version` + snapshot date; never claim exhaustiveness.
- **False confidence:** **score-threshold abstain** instead of forcing top-k; always return a verifiable `paper_id` + snippet; **system suggests, never auto-inserts**.
- **Query privacy:** LOCAL context = unpublished manuscript text → **brain opt-in, OFF by default**, retrieval/rerank fully local, per-request consent banner, auto-disable without key, no raw-context logging when brain off.
- **License hygiene:** core path stays permissive (corpus CC0, `bge` MIT, `ms-marco-MiniLM` Apache, SciNCL MIT, SPECTER2 Apache); flag research-only ids — `scirepeval` (ODC-BY), `scibert_scivocab_uncased` (no license), `sentence-transformers/specter` (unverified), `citeworth` (CC-BY-NC).

*Suggested visual:* Risk-register heat-strip (10 risks → mitigation) condensed to the 6 above, with a "permissive vs research-only" license traffic-light: green = shippable core (CC0 / MIT / Apache), amber = research-only.

---

## Slide 10 — Key Takeaways & Future Work

**Title:** Takeaways & Next Steps

- **What we built:** a SciLit-faithful **prefetch→rerank** citation recommender in `citerec` — fine-tuned context→cited-paper bi-encoder + gated cross-encoder, LOCAL & GLOBAL modes, a 5-decision agent FSM, and an abstain gate.
- **Why it's principled:** trained on **real citation edges** (not synthetic pairs); fully **license-clean default path** (CC0 corpus, MIT/Apache models); offline-safe (numpy/pandas/sklearn fallback).
- **Trust by design:** abstains rather than bluffing, excludes self-cites by default, keeps unpublished text local, and always returns a verifiable `paper_id`.
- **Future work:** iterative hard-negative refresh (train→re-embed→re-prefetch loop), a SciBERT cross-encoder for a SciLit-faithful reranker, post-2021 / multi-venue corpus refresh, and a cite-need gate ("does this sentence even need a citation?").
- **Reproducibility:** every HF id verified on the Hub (2026-06-26); GPU-adaptive training (H100→T4 via CachedMNRL); blue/green re-embed for safe index updates.

*Suggested visual:* Two-column "Done ✓ / Next →" board, with a small footer reiterating the headline metrics (Recall@K, MRR) and the central claim (fine-tune + rerank > zero-shot).

---

## Appendix (optional backup slides)

- **A1 — Verified model/dataset table:** the §2 stack (ids, licenses, params/dim) for Q&A defense.
- **A2 — Training config:** `SentenceTransformerTrainer` MNRL setup, the metric-key gotcha (`eval_citerec-val_cosine_ndcg@10`), GPU-profile table (H100 ~10–15 min → T4 CachedMNRL ~2–3.5 h).
- **A3 — Worked trace:** the full D1–D6 walk-through on the "transformer rerankers are too slow for [CITATION]" example.
- **A4 — GLOBAL results table:** R@10/R@20/R@50/MAP@10/nDCG@10/MRR skeleton.

---

*Deck length: 10 core slides (1–10) + up to 4 appendix/backup slides ≈ 12 slides as specified. This outline is the content plan; the auto-generated `slides.pptx` renders one slide per Section above, using the indicated title, bullets, and visual.*
