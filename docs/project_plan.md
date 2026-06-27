# P09 — Citation Recommendation System — Project Plan & Timeline

> **Doc spec:** Project Management & Teamwork (Section I.10).
> **Author:** Le Dinh Minh Quan — student 23127460 — *NLP in Industry* final assignment.
> **System under management:** `citerec` — a SciLit-style **Prefetch → Rerank** citation recommender (dense `bge-small` + BM25 + RRF → gated cross-encoder → self-citation/duplicate filter → abstain gate), with **LOCAL** (citation-context sentence → cited paper) and **GLOBAL** (query paper → reference set) modes.
> **Reference designs:** SciLit (Gu et al., ACL 2023 demo, [arXiv:2306.03535](https://arxiv.org/abs/2306.03535)) and Local Citation Recommendation with HAtten (Gu et al., ECIR 2022, [arXiv:2112.01206](https://arxiv.org/abs/2112.01206)).
> **Single source of truth:** [`docs/DESIGN_BRIEF.md`](./DESIGN_BRIEF.md) — all dataset/model ids, licenses, thresholds, and module names in this plan are taken verbatim from that brief (verified on the HF Hub 2026-06-26).

This is a solo course project. To exercise the *Project Management & Teamwork* competency honestly, the plan is written **as if delivered by a small cross-functional team** of five simulated roles. Each role owns a clear slice of the repository; where the same person (the author) plays every role, the role boundary is the *review gate* — the discipline of asking "would the backend owner accept this contract?" before merging across a module seam.

---

## 1. Objective, scope, and definition of done

**Objective.** Ship a reproducible, license-clean citation recommendation service that demonstrates the central SciLit claim: a **bi-encoder fine-tuned on real citation edges** (context → cited paper) beats zero-shot SPECTER2/SciNCL/bge, and adding a **cross-encoder reranker** lifts it further (target lift mirrors SciLit: prefetch-only Recall@10 ≈ 0.28 → reranked ≈ 0.45 on the arXiv-scale benchmark).

**In scope.** Two retrieval modes from one trained encoder; the deterministic FSM agent with five-plus decision points (D1–D5, optional D6); FastAPI `/recommend` + `/related/{id}` + Gradio UI + `citerec` CLI; Docker/HF-Space deployment on the permissive path; the evaluation protocol (Recall@K / MRR / MAP@K / nDCG@K) with baseline + ablation tables; the autoreport / monitoring / grading harness.

**Out of scope (explicitly deferred).** Post-2021 / non-arXiv corpus ingestion; multilingual or humanities coverage; a production model registry beyond the file-based `model_registry.py`; auto-insertion of citations into a manuscript (the system suggests, never writes).

**Definition of done (per milestone in §4).** A deliverable is "done" when (a) it has tests on the offline numpy/pandas/sklearn fallback path, (b) it passes the grading checklist (`grading/checklist.py`), and (c) the module contract it exposes is unchanged or versioned — never silently broken for a downstream module.

---

## 2. Delivery phases (timeline)

Eight phases run roughly sequentially with deliberate overlap (the offline fallback in Phase 0 lets API/UI work in Phase 6 start before training in Phase 2 finishes). Effort is expressed in **working days of a single full-time engineer**; in a real 5-person team the calendar would compress by the parallelism noted in the *Parallelism* column.

```
Phase 0  RESEARCH + SCAFFOLD   ████                      (brief, port P08 infra, seed corpus)
Phase 1  DATA / CITATION PAIRS     ██████                (scirepeval + unarXive + hard negs)
Phase 2  RETRIEVER TRAINING            ██████            (MNRL bi-encoder, GPU-adaptive)
Phase 3  RERANKER (optional)               ████          (CE on prefetcher top-K)
Phase 4  AGENT FSM + DECISIONS         ██████            (D1–D6, tools, trace)   ┐ overlaps P2/P3
Phase 5  INDEX BUILD + SERVING               ██████      (FAISS+BM25, /recommend, UI, CLI)
Phase 6  DEPLOY (Docker/Space)                   ████    (multi-stage image, demo index)
Phase 7  EVALUATION                                ██████ (protocol §7, baselines, ablation)
Phase 8  DOCS / REPORT / SLIDES                      ████ (autoreport, monitoring, grading)
         └ time →
```

| # | Phase | Primary repo modules touched | Key outputs | Effort (eng-days) | Parallelism |
|---|---|---|---|---|---|
| 0 | **Research & scaffold** | `config.py`, `data/corpus.py`, `data/samples.py`, all P08 ports | DESIGN_BRIEF locked; `seed_corpus.jsonl`; package imports on numpy/pandas/sklearn only | 3 | none (foundation) |
| 1 | **Data / citation pairs** | `data/citation_pairs.py` (NEW), `data/download_dataset.py` | triplet `Dataset{anchor,positive,negative}`; LOCAL pairs hydrated; hard-negative miner | 5 | with Phase 0 tail |
| 2 | **Retriever training** | `training/train_retriever.py`, `training/metrics.py` | `citerec-bge-small-ft` checkpoint; IR eval curves | 4 | needs Phase 1 |
| 3 | **Reranker training** (optional) | `training/train_reranker.py` (NEW) | `p09-citerec-reranker-minilm` checkpoint | 3 | needs Phase 2 |
| 4 | **Agent FSM + decisions** | `agent/cite_agent.py` (NEW), `agent/{state,policy,tools}.py`, `agent/llm_orchestrator.py` | D1–D6 FSM; typed tools; `ToolTrace` | 5 | overlaps Phase 2/3 |
| 5 | **Index build + serving** | `models/vector_store.py`, `models/bm25.py`, `search/{hybrid,engine}.py`, `api/*`, `cli.py` | FAISS+BM25 indices; `/recommend`, `/related`; Gradio; CLI | 5 | needs Phase 2 (index), 4 (agent) |
| 6 | **Deployment** | `Dockerfile`, `api/main.py`, `automation/autopilot.py` | multi-stage image; HF Space with baked demo index | 3 | needs Phase 5 |
| 7 | **Evaluation** | `training/{evaluate,tune}.py`, `analysis/{latency,error_analysis}.py` | baseline + ablation tables (§7); latency p50/p95 | 5 | needs Phase 2/3/5 |
| 8 | **Docs / report / slides** | `autoreport/*`, `monitoring/drift_report.py`, `grading/checklist.py` | report, slides, drift report, rubric checklist | 3 | needs Phase 7 |

**Total nominal effort:** ~36 eng-days solo. With the 5-role team and the overlaps above, the critical path (0 → 1 → 2 → 5 → 7 → 8) is ~25 working days.

---

## 3. Work breakdown by simulated role

Five roles map cleanly onto the repository's module groups. The **ownership boundary** is the module's public contract (a function signature, a `dict` shape, or an `index_version` string). Owners may refactor internals freely; cross-boundary changes require the downstream owner's review.

### 3.1 Role ownership map

| Role | Owns (modules) | Primary deliverables | Hands off to |
|---|---|---|---|
| **Data Engineer** | `data/corpus.py`, `data/citation_pairs.py` (NEW), `data/download_dataset.py`, `data/samples.py` | clean corpus `Paper{id,title,abstract,authors,fields,year,cited_ids}`; triplet `Dataset`; `seed_corpus.jsonl` | ML Eng (training pairs), Backend (corpus for index) |
| **ML Engineer** | `models/retriever.py`, `models/reranker.py`, `training/train_retriever.py`, `training/train_reranker.py` (NEW), `training/metrics.py`, `training/{evaluate,tune}.py` | fine-tuned bi-encoder + CE checkpoints; eval numbers | Backend (checkpoints), MLOps (versions) |
| **Backend Engineer** | `models/vector_store.py`, `models/bm25.py`, `search/{hybrid,engine,facets,expand,clusters}.py`, `agent/*`, `api/*`, `cli.py`, `logging_utils.py` | FAISS+BM25 indices; prefetch+rerank engine; FSM agent; `/recommend`, `/related`; Gradio; CLI | MLOps (Docker/Space), PM (demo) |
| **MLOps Engineer** | `models/model_registry.py`, `Dockerfile`, `automation/autopilot.py`, `monitoring/drift_report.py`, CI config | `index_version`/`model_version{}` discipline; multi-stage image; blue/green re-embed; drift monitor | all (release gate) |
| **Project Manager** | `autoreport/*`, `grading/checklist.py`, this plan, risk register | milestone tracking; report/slides; rubric self-grade; risk reviews | grader |

### 3.2 Detailed task list (epics → tasks, by role)

**Data Engineer — Epic: real citation supervision.**
- T-D1: Port `data/corpus.py`; extend `Paper` with `authors`, `year` (parsed from `versions`/`id`), `cited_ids`; `text = "title. abstract"`.
- T-D2: Build `data/citation_pairs.py` (NEW) — the core new supervision:
  - GLOBAL stream from `allenai/scirepeval` cfg `cite_prediction` (676.1K triplets; `cite_prediction_new` 6.2M for scale) — drop straight into `(anchor=query, positive=pos, negative=neg)`.
  - LOCAL stream from `saier/unarXive_citrec` (CC-BY-SA-4.0; train 1.9M) — hydrate the OpenAlex `label` id → title+abstract; mask the `marker` to `[CIT]`; keep ~200 chars of context (HAtten rule).
  - Synthetic arxiv-anchored weak positives over `gfissore/arxiv-abstracts-2021` (CC0) — **clearly labeled lower-weight / warm-up only**.
- T-D3: Hard-negative miner — Round 0 = supplied `neg` + BM25 top-K minus gold; Round 1+ = iterative re-embed → re-prefetch with **false-negative scrub** (exclude other true citations of the anchor; co-citations are the trap).
- T-D4: Split **by citing-paper, not by edge** (no val paper appears in any train pair); emit `Dataset` with columns `["anchor","positive","negative"]`.
- T-D5: `data/samples.py` → `seed_corpus.jsonl` (~46 NLP papers + hand-set citation links + local-context sentences) for the zero-network offline path.

**ML Engineer — Epic: train the prefetcher, then the reranker.**
- T-M1: Retarget `training/train_retriever.py` to `SentenceTransformerTrainer` with `MultipleNegativesRankingLoss` (scale 20.0, cos_sim); base = `BAAI/bge-small-en-v1.5` (MIT, 384-d) default, `malteos/scincl` (MIT, 768-d) domain-primary.
- T-M2: GPU auto-adapt — `bf16+tf32` on Ampere+ (H100/A100/L4), `fp16` on T4; pick batch from the GPU table; switch to `CachedMultipleNegativesRankingLoss` (`mini_batch_size=16`) when VRAM < 24GB or on OOM.
- T-M3: Wire `InformationRetrievalEvaluator`; select on `eval_citerec-val_cosine_ndcg@10` (the exact-key gotcha), **never `eval_loss`**.
- T-M4: Build `training/train_reranker.py` (NEW) — `CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")` with `BinaryCrossEntropyLoss`, 1 epoch, pairs `(context, candidate)` labelled 1.0 gold / 0.0 prefetcher-top-100-minus-gold.
- T-M5: Extend `training/metrics.py` with **MAP@k** (Recall@k/MRR/nDCG present from P08).

**Backend Engineer — Epic: prefetch+rerank engine and the agent.**
- T-B1: Port `models/vector_store.py` (FAISS; **dim guard** — index dim must equal encoder dim), `models/bm25.py`, `models/retriever.py`, `models/reranker.py`.
- T-B2: Port `search/{hybrid,engine}.py` — RRF (`k=60`) fuse → gated CE = SciLit prefetch+rerank.
- T-B3: Build `agent/cite_agent.py` (NEW) FSM: `S0 PARSE_CONTEXT → S1 DETECT_MODE → S2 PREFETCH → S3 FILTER_KNOWN → S4 COVERAGE_GATE(loop≤2) → S5 RERANK_GATE → S6 DECIDE_ABSTAIN → S7 PRESENT`, with the typed tools of §5.3 and `ToolTrace`.
- T-B4: Implement decisions D1–D6 with rule/brain clamp semantics (brain proposes from a closed legal set; rules clamp and win by policy).
- T-B5: `api/{main,schemas,dependencies,ui}.py` — `POST /recommend`, `GET /related/{paper_id}`, `GET /healthz` (refuses to serve on dim mismatch), `GET /version`; Gradio UI with privacy banner; `cli.py` subcommands `recommend`/`related`/`index`/`serve`/`train-reranker`.

**MLOps Engineer — Epic: versioning, image, monitoring.**
- T-O1: `models/model_registry.py` — pin `index_version` (e.g. `arxiv2021.v3-bge-small`) and `model_version{retriever,reranker,brain}`; scores comparable only within one `index_version`.
- T-O2: Multi-stage `Dockerfile` (CPU `faiss-cpu` default, CUDA via build arg); bake a cs.CL demo slice so the Space boots without 2M papers; full index via env `INDEX_URI`.
- T-O3: Blue/green re-embed — build new index under new version, validate Recall@K on held-out eval, atomic flip; `/healthz` blocks dim mismatch.
- T-O4: `monitoring/drift_report.py` + `automation/autopilot.py` end-to-end build runner; brain auto-disables when `ANTHROPIC_API_KEY` unset.

**Project Manager — Epic: tracking, report, self-grade.**
- T-P1: Maintain milestone/risk register (this doc).
- T-P2: `autoreport/*` → report + slides from eval artifacts.
- T-P3: `grading/checklist.py` rubric self-grade against the assignment criteria.

---

## 4. Milestones & deliverables

| M | Milestone | Gate (done-when) | Key deliverables | Owner | Depends on |
|---|---|---|---|---|---|
| **M0** | Scaffold + offline path | package imports & runs end-to-end on numpy/pandas/sklearn only | `seed_corpus.jsonl`, ported P08 infra, `config.py` extended | Data + Backend | — |
| **M1** | Citation pairs ready | triplet `Dataset` builds; paper-level split verified leak-free | `data/citation_pairs.py`, hard-neg miner, hydrated LOCAL pairs | Data Eng | M0 |
| **M2** | Retriever fine-tuned | beats zero-shot bge/SPECTER2/SciNCL on val nDCG@10/MRR | `citerec-bge-small-ft` checkpoint + IR curves | ML Eng | M1 |
| **M3** | Reranker fine-tuned (opt.) | lifts Recall@10 over prefetch-only on held-out | `p09-citerec-reranker-minilm` | ML Eng | M2 |
| **M4** | Agent FSM complete | D1–D5 fire correctly on worked example (§5.4); trace logged | `agent/cite_agent.py`, tools, `ToolTrace` | Backend | M0 (M2 for real scores) |
| **M5** | Service live | `/recommend`, `/related`, `/healthz`, Gradio, CLI all green; dim-guard enforced | FastAPI app + UI + CLI | Backend | M2, M4 |
| **M6** | Deployed | HF Space boots on baked demo index; brain auto-disabled w/o key | Docker image + Space | MLOps | M5 |
| **M7** | Evaluated | baseline + **prefetch-only vs prefetch+rerank** ablation tables filled; latency p50/p95 | results tables (§7), latency harness | ML + Backend | M2, M3, M5 |
| **M8** | Documented | report + slides generated; rubric checklist passes | report, slides, drift report, checklist | PM | M7 |

---

## 5. Risks & mitigations

Two registers: **delivery/project risks** (schedule, dependencies, environment) owned by the PM, and **product/ethics risks** (carried verbatim from DESIGN_BRIEF §8) co-owned by ML/Backend. Likelihood (L) and Impact (I) are Low/Med/High.

### 5.1 Delivery & technical risks

| # | Risk | L | I | Mitigation | Owner |
|---|---|---|---|---|---|
| R1 | **Embedding/index dim mismatch** — mixing 384-d (bge-small) and 768-d (SciNCL/SPECTER2) vectors in one FAISS index | Med | High | `vector_store.py` dim guard; `/healthz` refuses to serve on mismatch; 768-d fallback `bge-base` hot-swaps SciNCL without re-dimensioning | Backend |
| R2 | **`metric_for_best_model` key error** — `load_best_model_at_end` silently breaks on a wrong metric key | Med | Med | use exact key `eval_citerec-val_cosine_ndcg@10`; log one eval step and copy the printed key; CI asserts the key exists | ML Eng |
| R3 | **OOM on small GPU (T4/L4)** during MNRL | High | Med | GPU auto-adapt rule; `CachedMultipleNegativesRankingLoss` `mini_batch_size=16` (logical batch 256); halve batch for 110M bases | ML Eng |
| R4 | **Train/val leakage** at paper level (co-citations as false negatives) | Med | High | split by **citing-paper not edge**; false-negative scrub in hard-neg mining; cross-domain held-out categories | Data Eng |
| R5 | **No `nianlonggu/*` HF checkpoints** (404) | Low | High | never hardcode `nianlonggu/...` ids; reproduce Prefetch+Rerank with verified bases; fetch SciLit weights via GitHub scripts only | ML Eng |
| R6 | **`arxiv-abstracts-2021` has no citation edges** | High | Med | use as candidate pool/offline base only; real supervision from scirepeval (GLOBAL) + unarXive (LOCAL); synthetic arxiv pairs labelled weak | Data Eng |
| R7 | **License contamination** in shippable model | Med | High | keep shippable path permissive (corpus CC0; bge MIT / SPECTER2 Apache / SciNCL MIT / ms-marco-MiniLM Apache); flag `scirepeval` (ODC-BY, research-only redistribution), `scibert` (no tag), `citeworth` (CC-BY-NC) as research-only | MLOps |
| R8 | **Reranker overfits** (rerankers overfit fast) | Med | Med | 1 epoch; select on `eval_citerec-rerank_ndcg@10`; train only after prefetcher so negatives are realistic | ML Eng |
| R9 | **Solo bottleneck** — one person is all five roles | High | Med | offline fallback decouples phases; M-gated reviews force the "would the downstream owner accept this contract?" check before each merge | PM |

### 5.2 Product & ethics risks (from DESIGN_BRIEF §8, condensed)

| # | Risk | Mitigation |
|---|---|---|
| E1 | Popularity / Matthew-effect bias | report head-vs-tail Recall; offer log-citation-count debiasing |
| E2 | Self-citation gaming | `exclude_self` **on by default** (id / near-dup title / same arXiv-base versions); cap same-author fraction |
| E3 | Coverage & recency (corpus ends 2021, arXiv-only) | display `index_version` + snapshot banner; blue/green re-embed; never claim exhaustiveness |
| E4 | Missing-citation false confidence | **score-threshold abstain** (LOCAL τ=0.35, GLOBAL τ=0.25) instead of forcing top-k; always return verifiable `paper_id` + snippet |
| E5 | Hallucinated citation sentences | default stub = rule-based `(Author, Year)` over a real id; brain only polishes phrasing; label "draft — verify" |
| E6 | Query privacy (unpublished manuscript text) | brain **opt-in, OFF by default**; core path fully local/offline; privacy banner; auto-disable without key; no raw-context logging when brain off |

---

## 6. Reflection — scaling this to a real team

The course project is solo, but the architecture was deliberately built so the same codebase would scale to a real team with minimal re-org. The reflection below is the *Project Management & Teamwork* deliverable proper.

### 6.1 Ownership boundaries are module contracts

Each role in §3 owns a contiguous slice of `src/citerec/`, and the seams between slices are *typed contracts*, not shared mutable state:

- **Data → ML** seam = the `Dataset` with columns `["anchor","positive","negative"]`. The Data Engineer can change how negatives are mined without the ML Engineer changing a line, as long as the columns hold.
- **ML → Backend** seam = a checkpoint directory plus a `model_version{}` string. The Backend Engineer never imports training code; they load a checkpoint by version.
- **Backend → MLOps** seam = the `index_version`/`model_version{}` pins and the `/healthz` readiness contract (dim-match, index loaded). MLOps can re-embed blue/green and flip indices atomically because scores are only ever compared *within* one `index_version`.
- **Everyone → PM** seam = the eval artifact tables (§7) and the grading checklist.

Because every tool returns the uniform `{"ok","data","meta","error"}` shape and heavy deps are lazy-imported, a new contributor can run and test the whole pipeline on the numpy/pandas/sklearn fallback before touching a GPU. This is the single biggest team-scaling lever: **onboarding requires no model download and no network**.

### 6.2 CI & review gates

A real team would wire CI around the gates already implied by the design:

1. **Lint + type check** on every PR (`Query`, `Candidate`, `ToolResult` are `TypedDict`s — type errors at the seams fail fast).
2. **Offline test suite** — the package must import and the agent must run end-to-end with only numpy/pandas/sklearn; this is the smoke gate on every commit and needs no GPU runner.
3. **Contract tests** — assert `/healthz` refuses to serve on dim mismatch; assert `metric_for_best_model` key exists; assert paper-level split has zero train/val overlap.
4. **Eval regression gate (nightly / pre-release)** — re-run the §7 protocol on a fixed held-out slice; block a model bump if Recall@10 or MRR regresses beyond a tolerance. This is the gate that prevents a "better val loss, worse retrieval" regression (MNRL loss drops while retrieval plateaus).
5. **License gate** — CI fails if any model/dataset on the *shippable* path is not in the permissive allowlist (CC0 corpus; MIT/Apache models); research-only ids (`scirepeval` ODC-BY, `scibert` no-tag, `citeworth` CC-BY-NC) are allowed only behind a `research_only=True` flag.

### 6.3 Model registry & versioning

`models/model_registry.py` is the file-based stand-in for a real registry (MLflow / W&B / HF Hub model cards). The discipline it encodes scales directly:
- Every served artifact carries an immutable version: `index_version` (`arxiv2021.v3-bge-small`) and `model_version{retriever,reranker,brain}`.
- `/version` exposes the pinned versions + git SHA + corpus snapshot date, so any reported score is reproducible.
- **Blue/green re-embed** is the team-scale deploy ritual: build under a new version, validate on held-out eval, atomic flip, keep the old index for rollback. No in-place mutation of a live index ever happens.

### 6.4 Communication cadence (simulated)

In a real team the M-gates in §4 become the standing rituals: a short standup per phase, a demo at each milestone (M2 checkpoint review, M5 service demo, M7 results readout), and a written risk review at M1 and M7 (the two highest-uncertainty points — data quality and final numbers). The PM's risk register (§5) is the living artifact carried across those reviews.

### 6.5 What I would add with more people/time

- A proper feature store for the corpus + embeddings so re-embeds are incremental, not full rebuilds.
- A managed registry (MLflow) replacing the file-based `model_registry.py`, with automated promotion from staging → prod on the eval-regression gate.
- Sharded FAISS by category/year for horizontal scale (merge shards via RRF), enabling category-scoped queries and independent shard re-embeds.
- A human-in-the-loop acceptance-rate dashboard feeding the business metrics (suggestion acceptance, time-to-find-citation) back into hard-negative mining.

---

## 7. Appendix — phase-to-build-order cross-check

The brief's **build order** maps 1:1 onto the phases here, confirming the plan tracks the system as actually built:

| Brief build step | Plan phase / milestone |
|---|---|
| (1) port P08 infra + `seed_corpus.jsonl` offline path | Phase 0 / M0 |
| (2) wire datasets (`data/citation_pairs.py`, `download_dataset`) | Phase 1 / M1 |
| (3) fine-tune bi-encoder (scirepeval + unarXive, GPU-adaptive MNRL) | Phase 2 / M2 |
| (4) build FAISS+BM25 indices over arxiv corpus | Phase 5 / M5 |
| (5) `cite_agent.py` FSM + tools + decisions | Phase 4 / M4 |
| (6) optional `train_reranker.py` | Phase 3 / M3 |
| (7) `/recommend` API + Gradio + CLI + Docker/Space | Phase 5–6 / M5–M6 |
| (8) eval protocol §7 + results tables | Phase 7 / M7 |
| (9) reports / monitoring / grading | Phase 8 / M8 |

**License-clean default path throughout:** corpus CC0, models MIT/Apache, brain opt-in — the same invariant the CI license gate (§6.2) enforces.
