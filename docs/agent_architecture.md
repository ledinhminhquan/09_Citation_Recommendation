# P09 — Agentic AI Component (Section I.7)

> **Project:** P09 — Citation Recommendation System
> **Author:** Le Dinh Minh Quan (student 23127460)
> **Course:** NLP in Industry — final assignment
> **Reference design:** SciLit (ACL 2023 demo, [arXiv:2306.03535](https://arxiv.org/abs/2306.03535)) + Local Citation Recommendation with HAtten (ECIR 2022, [arXiv:2112.01206](https://arxiv.org/abs/2112.01206)).
> **This document** is the centerpiece of the report: it specifies the **deterministic finite-state agent** that turns a single trained bi-encoder (+ optional cross-encoder) into a multi-step, tool-using, decision-making recommender — the `CiteAgent` in `src/citerec/agent/cite_agent.py`.

---

## 1. Why an agent (and not a single forward pass)

A naive citation recommender is one function: embed the query, take the top-K nearest neighbours, return them. That is *not* what a usable system does, and it is not what SciLit/HAtten do. Real citation recommendation requires **multi-step reasoning over intermediate model outputs**:

1. The same trained encoder must serve **two different jobs** — recommend the *one* paper that belongs at a specific in-text marker (LOCAL), or the *set* of papers a whole manuscript should cite (GLOBAL). The agent must decide which.
2. The model's own retrieval output must be **inspected and filtered** — a citation recommender that recommends the citing paper itself, or a paper already in the reference list, is broken.
3. Retrieval can **fail quietly**: if the prefetch pool is shallow or lexically thin, the right answer may simply not be in the candidate set. The agent must detect this and **widen** before ranking.
4. The expensive cross-encoder must run **only when it will change the answer** — reranking 200 pairs costs ~70 ms on GPU; firing it on an already-confident, unambiguous result wastes the budget.
5. The system must be willing to say **"no confident citation here"** rather than fabricate confidence — academic trust depends on calibrated abstention, not a forced top-K.

Each of these is a **decision on the model's own intermediate output** (an RRF score, a coverage statistic, a rank margin, a calibrated confidence). The agent is the deterministic state machine that sequences the tools and makes those decisions auditable. This is precisely the brief's mandate for Section I.7: *multi-step reasoning, tool usage, and decision-making on intermediate outputs.*

**Design contract (shared with the P08 `scisearch` agent):**

- The control flow is a **deterministic FSM** — same input + same indices + same thresholds ⇒ same output. No "the LLM decides what to do next."
- Every tool exposes a **uniform `run() -> dict`** contract: `{"ok", "data", "meta", "error"}`.
- Every state transition and every decision is appended to a **`ToolTrace`** audit log, so the full reasoning chain is reconstructable from the response.
- An **optional LLM brain** (`claude-opus-4-8`) may *only* propose a value **from a closed legal set** at each decision point; deterministic rules **clamp** the proposal to hard bounds and **win on policy**. The brain is **opt-in and OFF by default** (privacy — see §9). With no `ANTHROPIC_API_KEY`, the agent is fully rule-driven and entirely local.

---

## 2. The state machine at a glance

The agent is an eight-state FSM with a bounded widen-loop. States are uppercase `S0…S7`; the five mandatory decision points are `D1…D5` (plus an optional generation gate `D6`).

```
   raw query  (manuscript passage w/ [CITATION] marker, and/or title+abstract, already_cited_ids)
        │
        ▼
  ┌──────────────────────────┐
  │ S0  PARSE_CONTEXT        │  strip & mask marker → [CIT]; trim local_context (~200 chars);
  │  ContextParser.run()     │  emit Query{citing_title?, citing_abstract?, local_context?,
  └────────────┬─────────────┘             marker_span?, already_cited_ids}
               ▼
  ┌──────────────────────────┐   D1  ── mode routing ──►
  │ S1  DETECT_MODE          │   has_local_context AND ≤ τ_ctx(60w) → LOCAL
  │  ModeDetector.run()      │   only title/abstract → GLOBAL ; both → MIXED
  └────────────┬─────────────┘   build query_text per mode
               ▼
  ┌────────────────────────── S2  PREFETCH ─────────────────────────────────────┐
  │   DensePrefetch (FAISS / bge|scincl)        BM25Prefetch (rank_bm25)         │
  │            └─────────────────┐      ┌────────────────┘                       │
  │                          RRFFuse (k=60) → top-N pool   meta{overlap_frac}    │
  └────────────┬────────────────────────────────────────────────────────────────┘
               ▼
  ┌──────────────────────────┐   D2  ── self-cite / already-cited / dup ──►
  │ S3  FILTER_KNOWN         │   drop self-cite (id | title≈0.95+author | same arXiv-base);
  │  KnownCiteFilter.run()   │   drop already_cited (unless GLOBAL & show_existing); dedup
  └────────────┬─────────────┘
               ▼
  ┌──────────────────────────┐   D3  ── coverage gate ──►  WIDEN  (N↑, query-expand, re-fuse)
  │ S4  COVERAGE_GATE        │   cov = f(rrf_top1, pool_size, overlap_frac)         │ loop ≤ 2
  │  CoverageGate.run()      │ ◄─────────────────────────────────────────────────────┘
  └────────────┬─────────────┘   (re-enters S2 PREFETCH with next_n + expansion_terms)
               ▼
  ┌──────────────────────────┐   D4  ── rerank gate ──►
  │ S5  RERANK_GATE          │   ambiguous(margin<τ | pool>K_big) → CE on top-Kr
  │  CrossRerank.run()       │   (LOCAL Kr=100, GLOBAL Kr=50) ; else keep RRF order
  └────────────┬─────────────┘
               ▼
  ┌──────────────────────────┐   D5  ── confidence / abstain ──►  ABSTAIN {nearest top3}
  │ S6  DECIDE_ABSTAIN       │   best < τ_abstain (LOCAL 0.35 / GLOBAL 0.25) → abstain
  │  DecideAbstain.run()     │
  └────────────┬─────────────┘
               ▼
  ┌──────────────────────────┐   D6 (opt) ── generation gate ──►
  │ S7  PRESENT              │   ranked recommendations[] + rule-based "(Author, Year)" stub
  │  CiteGenerator.run()(opt)│   (+ optional T5/LLM citation-sentence when generate=on & confident)
  └────────────┬─────────────┘
               ▼
   {mode, recommendations[], scores, abstained?, citation_sentence_stub, trace}
```

**State summary table:**

| State | Tool (class) | Input | Output (`data`) | Decision |
|---|---|---|---|---|
| S0 `PARSE_CONTEXT` | `ContextParser` | raw str/dict | `Query` (marker masked, context trimmed) | — |
| S1 `DETECT_MODE` | `ModeDetector` | `Query` | `{mode, query_text}` | **D1** |
| S2 `PREFETCH` | `DensePrefetch` ∥ `BM25Prefetch` → `RRFFuse` | `query_text`, `n` | `List[Candidate]` (`source="rrf"`), `meta{overlap_frac}` | — |
| S3 `FILTER_KNOWN` | `KnownCiteFilter` | candidates, `Query` | filtered `List[Candidate]`, `meta{dropped_self,dropped_cited}` | **D2** |
| S4 `COVERAGE_GATE` | `CoverageGate` | candidates, `meta` | `{widen, next_n, expansion_terms}` | **D3** |
| S5 `RERANK_GATE` | `CrossRerank` | `Query`, candidates | reranked `List[Candidate]` (`source="ce"`) | **D4** |
| S6 `DECIDE_ABSTAIN` | `DecideAbstain` | candidates, `mode` | `{abstained, reason, recommendations}` | **D5** |
| S7 `PRESENT` | `CiteGenerator` (opt) | `Query`, top-K | `{citing_sentence, used_ids}` + final payload | **D6** (opt) |

---

## 3. Tool contracts — the uniform `run() -> dict`

Every stage is a **tool**: a small object with a single `run()` method that returns a `ToolResult` dict. This uniformity is what lets the FSM driver treat each state identically — call `run()`, check `ok`, log to `ToolTrace`, read `data`, advance. It is also what makes the **offline-fallback** guarantee possible: every heavy dependency (`torch`, `faiss`, `sentence-transformers`, `transformers`, `datasets`, `anthropic`) is **lazy-imported inside `run()`**, so each tool degrades to a numpy/pandas/sklearn path with no GPU libraries and no network.

### 3.1 Shared types

```python
from typing import Any, List, Optional, Tuple, Union, TypedDict

Query = TypedDict("Query", {
    "citing_title":      Optional[str],
    "citing_abstract":   Optional[str],
    "local_context":     Optional[str],
    "marker_span":       Optional[Tuple[int, int]],
    "already_cited_ids": List[str],
})

Candidate = TypedDict("Candidate", {
    "paper_id": str, "title": str, "abstract": str, "authors": List[str],
    "score": float, "source": str,            # source: dense | bm25 | rrf | ce
})

ToolResult = TypedDict("ToolResult", {
    "ok": bool, "data": Any, "meta": dict, "error": Optional[str],
})
```

Every tool returns `{"ok": bool, "data": ..., "meta": {...}, "error": str | None}`. `ok=False` never raises through the FSM — the driver logs the error and either falls back (degraded path) or short-circuits to a safe `ABSTAIN`.

### 3.2 Stage-tool signatures (`src/citerec/agent/tools.py`)

```python
class ContextParser:    # S0  -> data: Query  (marker masked to [CIT], local_context ~200 chars)
    def run(self, raw: Union[str, dict]) -> ToolResult: ...

class ModeDetector:     # S1/D1 -> data: {"mode": "LOCAL|GLOBAL|MIXED", "query_text": str}
    def run(self, q: Query, tau_ctx: int = 60, brain: "Brain | None" = None) -> ToolResult: ...

class DensePrefetch:    # S2  (BGE/SciNCL + FAISS; fallback TF-IDF + sklearn NN) -> List[Candidate] source="dense"
    def run(self, query_text: str, n: int = 200) -> ToolResult: ...

class BM25Prefetch:     # S2  (rank_bm25 / sklearn BM25-lite)               -> List[Candidate] source="bm25"
    def run(self, query_text: str, n: int = 200) -> ToolResult: ...

class RRFFuse:          # S2  -> List[Candidate] source="rrf"; meta={"overlap_frac": float}
    def run(self, ranked_lists: List[List[Candidate]], k: int = 60) -> ToolResult: ...

class KnownCiteFilter:  # S3/D2 -> List[Candidate]; meta={"dropped_self": int, "dropped_cited": int}
    def run(self, cands: List[Candidate], q: Query,
            show_existing: bool = False, brain=None) -> ToolResult: ...

class CoverageGate:     # S4/D3 -> {"widen": bool, "next_n": int, "expansion_terms": List[str]}
    def run(self, cands: List[Candidate], meta: dict,
            tau_score=0.40, n_min=30, tau_ov=0.15, brain=None) -> ToolResult: ...

class CrossRerank:      # S5/D4 (ms-marco-MiniLM-L6-v2 / SciBERT-CE; sklearn cosine fallback)
    def run(self, q: Query, cands: List[Candidate], kr: int = 100,
            margin: float = None, tau_margin=0.05, k_big=100, brain=None) -> ToolResult: ...

class DecideAbstain:    # S6/D5 -> {"abstained": bool, "reason": str|None, "recommendations": List[Candidate]}
    def run(self, cands: List[Candidate], mode: str, tau_abstain: float = None,
            tau_hard=0.15, tau_gap=0.20, brain=None) -> ToolResult: ...

class CiteGenerator:    # S7/D6 (optional T5/LLM; off by default) -> {"citing_sentence": str, "used_ids": List[str]}
    def run(self, q: Query, top_k: List[Candidate], k_gen: int = 5,
            keywords: List[str] = (), brain=None) -> ToolResult: ...
```

### 3.3 Orchestration objects (`src/citerec/agent/`)

```python
class ToolTrace:        # agent/state.py — append-only audit log
    def log(self, state: str, tool: str, decision: Optional[str],
            rule_value: Any, brain_value: Any, chosen: Any, reason: str) -> None: ...

class Brain:            # agent/llm_orchestrator.py — optional claude-opus-4-8 brain
    def propose(self, decision_id: str, context: dict, legal: list) -> Any: ...
        # CONTRACT: always returns a value that is a member of `legal`.
        # On API error / no key / out-of-set reply -> returns legal[<rule_default>] (never raises).

class CiteAgent:        # agent/cite_agent.py — the FSM driver
    def recommend(self, raw, generate: bool = False, use_brain: bool = False) -> ToolResult: ...
        # data: {"mode", "recommendations": [Candidate], "abstained": bool,
        #        "citing_sentence": Optional[str], "trace": List[dict]}
```

**`ToolTrace` row schema.** Each decision logs all three candidate values so the audit is complete even when the brain is on:

| field | meaning |
|---|---|
| `state` | `S0…S7` |
| `tool` | class name that produced the value |
| `decision` | `D1…D6` or `None` for non-decision steps |
| `rule_value` | what the deterministic rule alone would choose |
| `brain_value` | what the LLM proposed (or `None` if brain off) |
| `chosen` | the value actually used (rule clamp applied) |
| `reason` | short human-readable justification |

The `trace` is returned verbatim in the API response under `decisions{}`/`trace[]` and surfaced in the Gradio "Why this paper?" expander.

---

## 4. The five decision points (the heart of Section I.7)

Each decision is a **predicate on the model's own intermediate output**, a **deterministic rule branch**, and a bounded **brain proposal** clamped by that rule. The brain never invents free-form actions — it picks from a **closed legal set**, and the rule both bounds the legal set and overrides on policy conflict.

| # | State | Predicate / threshold (on intermediate output) | Rule branch | Brain may propose (clamped to legal set) |
|---|---|---|---|---|
| **D1** | S1 `DETECT_MODE` | `has_local_context AND len(local_context.split()) ≤ τ_ctx` (60 words / 200 chars); `marker_present` | TRUE → **LOCAL** (query = masked context + title + abstract; short list K≈10). FALSE → **GLOBAL** (query = title+abstract; ref-set K≈20–50) | `mode ∈ {LOCAL, GLOBAL, MIXED}`; MIXED only if **both** context & abstract exist; **rule forces L/G if a signal is missing** |
| **D2** | S3 `FILTER_KNOWN` | per candidate: `same_paper` (id match, OR title cos ≥ 0.95 + author overlap) → self-cite; `c.id ∈ already_cited_ids` | always drop self-cites; drop already-cited **unless** `GLOBAL AND show_existing` (then keep + flag); dedup by `(title, authors)`, keep highest RRF | which already-cited to keep as "reinforcing" (closed set = the current `already_cited_ids`); **rule still removes exact self-cites unconditionally** |
| **D3** | S4 `COVERAGE_GATE` | `cov = f(rrf_top1, pool_size, overlap_frac)`; **fire if** `rrf_top1 < 0.40 OR pool_size < 30 OR overlap_frac < 0.15` | **WIDEN**: N 200→500→1000, relax BM25 / add ≤3 expansion keywords, re-fuse; loop ≤ `max_widen = 2` | `next_N ∈ {200, 500, 1000, 2000}` + ≤3 expansion keywords (closed vocab = abstract tokens); **rule caps N and the widen count** |
| **D4** | S5 `RERANK_GATE` | `margin = rrf[1].score − rrf[2].score`; `ambiguous = margin < 0.05 OR pool_size > 100` | ambiguous → CE on **top Kr** (LOCAL Kr=100, GLOBAL Kr=50); else keep RRF order, **skip CE** | `Kr ∈ {25, 50, 100, 200}` + `rerank ∈ {on, off}`; **rule forces rerank on below the hard ambiguity floor; clamps Kr ≤ pool_size and to the latency budget** |
| **D5** | S6 `DECIDE_ABSTAIN` | `best = max final score`; `abstain = best < τ_abstain` (LOCAL 0.35, GLOBAL 0.25) **OR** all top within `τ_flat` | abstain → `{abstained: true, reason, nearest: top3}`; else ranked list, truncated where score drops > `τ_gap` | `abstain ∈ {true, false}` + reason; **brain cannot un-abstain below the hard floor `τ_hard = 0.15`; it may only abstain *more* conservatively** |
| **D6** *(opt)* | S7 `PRESENT` | `generate_on AND top1.score ≥ τ_gen AND mode ∈ {LOCAL, MIXED}` (SciLit "Best-of-top-K", K=5–10) | fire → `CiteGenerator` with `(local_context, keywords, top-K cited abstracts)`; else **list-only** | `K_gen ∈ {1, 5, 10}` + ≤3 keywords (closed = query/candidate tokens); **rule clamps K_gen ≤ confident-pool; never generates when abstained** |

### 4.1 D1 — Mode routing (operates on the parsed `Query` shape)

**Intermediate output inspected:** the structure of the parsed query — is there a `local_context`, how long is it, is a marker present, is there a title/abstract.

```
predicate:  has_ctx   = local_context is not None and local_context.strip() != ""
            ctx_short  = len(local_context.split()) <= tau_ctx           # tau_ctx = 60 words
            has_abs    = citing_title or citing_abstract

rule:       if has_ctx and ctx_short:        mode = LOCAL
            elif has_abs and not has_ctx:     mode = GLOBAL
            elif has_ctx and has_abs:         mode = MIXED      # both signals available
            else:                             mode = GLOBAL     # safe default
```

The two modes pool the **same trained citation edges** differently (see the trainable-core doc): LOCAL builds `query_text = "[CONTEXT] {ctx} [TITLE] {title} [ABS] {abstract}"` and expects a usually-single gold paper; GLOBAL builds `query_text = "[TITLE] {title} [ABS] {abstract}"` and expects a multi-relevant reference set. **Brain role:** may upgrade an ambiguous LOCAL+abstract case to `MIXED`, but the rule **forces** L or G whenever one signal is absent — the brain cannot, e.g., claim LOCAL when there is no context.

### 4.2 D2 — Self-citation / already-cited filter (operates on the retrieved candidate set)

**Intermediate output inspected:** the prefetched candidates themselves — their ids, titles, authors, versions, against the citing paper and the existing reference list.

```
for c in cands:
    is_self  = (c.paper_id == citing_id)
             or (title_cos(c.title, citing_title) >= 0.95 and author_overlap(c, q) > 0)
             or same_arxiv_base_version(c.paper_id, citing_id)
    is_known = c.paper_id in q["already_cited_ids"]

    if is_self:                              drop  (dropped_self += 1)            # unconditional
    elif is_known and not (mode == GLOBAL and show_existing):
                                             drop  (dropped_cited += 1)
# then dedup by (normalized_title, authors), keeping the highest-RRF copy
```

This is the decision that makes the output *a citation recommender* rather than a generic search engine: it acts on the model's retrieved list to remove the three classes of useless results (the paper recommending itself, papers already cited, near-duplicate arXiv versions). `exclude_self` is **on by default** (ethics risk #2 — self-citation gaming). **Brain role:** may flag an already-cited paper as worth *re-surfacing* as "reinforcing" evidence, drawn only from the closed set of current ids; the rule still removes exact self-cites no matter what the brain says.

### 4.3 D3 — Prefetch-coverage gate (operates on retrieval-quality statistics)

**Intermediate output inspected:** statistics of the fused pool — the top RRF score (is anything strongly matched?), the pool size after filtering (did we even retain enough candidates?), and `overlap_frac` from `RRFFuse.meta` (how much do dense and lexical agree? — disagreement signals a hard query).

```
cov_low =  rrf_top1 < tau_score(=0.40)
        or pool_size < n_min(=30)
        or overlap_frac < tau_ov(=0.15)

if cov_low and widen_count < max_widen(=2):
    next_n          = escalate(current_n)      # 200 -> 500 -> 1000 -> 2000
    expansion_terms = top_tfidf_terms(query, k<=3)        # closed vocab = abstract tokens
    widen = True   ->  RE-ENTER S2 PREFETCH with (next_n, expansion_terms), then re-fuse
else:
    widen = False  ->  proceed to S5
```

This is the **multi-step reasoning loop**: the agent does not blindly rank whatever it first retrieved. If the model's own retrieval looks shallow, it **goes back a step**, widens N, optionally adds ≤3 query-expansion keywords, re-fuses, and re-checks — up to twice. This directly mitigates the "missing-citation false confidence" risk: a thin pool is widened before it is ever ranked or abstained on. **Brain role:** may pick `next_N` and propose expansion keywords from the abstract's own tokens; the rule caps both N and the widen count so the loop always terminates.

### 4.4 D4 — Rerank gate (operates on the rank-score margin)

**Intermediate output inspected:** the **margin** between the top two fused candidates and the pool size — i.e., is the ordering already decisive, or is it a close call worth the cross-encoder's cost?

```
margin    = rrf[0].score - rrf[1].score
ambiguous = (margin < tau_margin(=0.05)) or (pool_size > k_big(=100))

if ambiguous:
    Kr = 100 if mode == LOCAL else 50          # clamp Kr <= pool_size and to budget
    cands = CrossRerank(query, cands[:Kr])      # CE: (context, candidate_title_abstract)
    # source of reranked rows becomes "ce"
else:
    pass                                        # keep RRF order, skip the 70 ms CE pass
```

This is the **cost-aware tool-usage decision**: the cross-encoder (`cross-encoder/ms-marco-MiniLM-L6-v2`, VERIFIED Apache-2.0; SciLit-faithful variant swaps in `allenai/scibert_scivocab_uncased`, research-only) is the dominant latency cost (~70 ms / 200 pairs on GPU). The agent fires it **only when the prefetch ordering is ambiguous** — a tight top-2 margin or an oversized pool — and otherwise trusts the RRF order. When the rerank *does* fire, it materially changes the answer (in the worked example it lifts the seminal transformer paper to the top). **Brain role:** may choose `Kr` and toggle rerank within the legal set; the rule forces rerank on below the hard ambiguity floor and never lets `Kr` exceed the pool size or the latency budget.

### 4.5 D5 — Confidence / abstain gate (operates on the final calibrated score)

**Intermediate output inspected:** the **final** best score (post-rerank if D4 fired, else top RRF) and the flatness of the top of the list — is any candidate confidently relevant, or are they all weak/indistinguishable?

```
best     = max(final scores)
flat     = (top-3 spread) < tau_flat
abstain  = (best < tau_abstain) or flat        # tau_abstain: LOCAL 0.35, GLOBAL 0.25

if abstain:
    return {abstained: True,
            reason: "no candidate above confidence threshold",
            recommendations: top3_as_nearest}      # transparency, not a recommendation
else:
    return {abstained: False,
            recommendations: truncate_where_score_drops(cands, tau_gap=0.20)}
```

This is the **trust-calibration decision** and the most important one for the brief's ethics posture (risk #4). The system **suggests, never forces** — when nothing clears the bar it returns an honest "no strong candidate" plus the three nearest (so the user sees *why* it abstained), rather than a confident-looking but wrong top-1. **Brain role:** may abstain *more* conservatively, but **cannot un-abstain below the hard floor `τ_hard = 0.15`** — the brain can never manufacture confidence the model does not have.

### 4.6 D6 — Generation gate (optional; operates on top-1 confidence + mode)

**Intermediate output inspected:** the confidence of the top recommendation and the mode.

```
fire = generate_on and (top1.score >= tau_gen) and (mode in {LOCAL, MIXED}) and not abstained
if fire:
    CiteGenerator(local_context, keywords<=3, top-K cited abstracts)   # K_gen in {1,5,10}
    # rule-based "(Author, Year)" stub by default; T5/LLM only polishes phrasing
```

Generation is **off by default**. Even when on, the default citation sentence is a **rule-based `(Author, Year)` stub over a real `paper_id`** — the brain may only *polish phrasing*, never source the id (risk #5: hallucinated citations). The gate never fires when the agent abstained.

---

## 5. FSM driver pseudocode (`CiteAgent.recommend`)

```python
def recommend(self, raw, generate=False, use_brain=False) -> ToolResult:
    trace = ToolTrace()
    brain = Brain() if use_brain and has_api_key() else None     # auto-disable w/o key

    # ---- S0 PARSE_CONTEXT ----------------------------------------------------
    q = ContextParser().run(raw).data                            # marker masked, ctx trimmed
    trace.log("S0", "ContextParser", None, None, None, q, "parsed & masked marker")

    # ---- S1 DETECT_MODE  (D1) ------------------------------------------------
    md = ModeDetector().run(q, tau_ctx=60, brain=brain)
    mode, query_text = md.data["mode"], md.data["query_text"]
    trace.log("S1", "ModeDetector", "D1",
              rule_value=md.meta["rule_mode"], brain_value=md.meta.get("brain_mode"),
              chosen=mode, reason=md.meta["reason"])

    # ---- S2..S4  PREFETCH -> FILTER -> COVERAGE (bounded widen loop) ----------
    n, widen_count = 200, 0
    while True:
        dense = DensePrefetch().run(query_text, n=n).data
        bm25  = BM25Prefetch().run(query_text, n=n).data
        fused = RRFFuse().run([dense, bm25], k=60)
        cands, meta = fused.data, fused.meta                     # meta.overlap_frac
        trace.log("S2", "RRFFuse", None, None, None,
                  {"pool": len(cands), "overlap": meta["overlap_frac"]}, "dense+bm25 fused")

        # ---- S3 FILTER_KNOWN  (D2) -------------------------------------------
        flt = KnownCiteFilter().run(cands, q, show_existing=(mode == "GLOBAL"), brain=brain)
        cands = flt.data
        trace.log("S3", "KnownCiteFilter", "D2", flt.meta["rule_drop"],
                  flt.meta.get("brain_keep"), flt.meta, "self/dup/already-cited removed")

        # ---- S4 COVERAGE_GATE  (D3) ------------------------------------------
        cg = CoverageGate().run(cands, meta, brain=brain)
        trace.log("S4", "CoverageGate", "D3", cg.meta["rule_widen"],
                  cg.meta.get("brain_widen"), cg.data, cg.meta["reason"])
        if cg.data["widen"] and widen_count < 2:
            n = cg.data["next_n"]
            query_text = expand(query_text, cg.data["expansion_terms"])
            widen_count += 1
            continue                                            # re-enter S2
        break

    # ---- S5 RERANK_GATE  (D4) ------------------------------------------------
    margin = cands[0]["score"] - cands[1]["score"] if len(cands) > 1 else 1.0
    rr = CrossRerank().run(q, cands, kr=(100 if mode == "LOCAL" else 50),
                           margin=margin, brain=brain)
    cands = rr.data
    trace.log("S5", "CrossRerank", "D4", rr.meta["rule_rerank"],
              rr.meta.get("brain_rerank"), rr.meta["used"], rr.meta["reason"])

    # ---- S6 DECIDE_ABSTAIN  (D5) ---------------------------------------------
    da = DecideAbstain().run(cands, mode, brain=brain)
    trace.log("S6", "DecideAbstain", "D5", da.meta["rule_abstain"],
              da.meta.get("brain_abstain"), da.data["abstained"], da.meta["reason"])
    recs, abstained = da.data["recommendations"], da.data["abstained"]

    # ---- S7 PRESENT  (+ optional D6 generation) ------------------------------
    citing_sentence = None
    if generate and not abstained and mode in ("LOCAL", "MIXED") and recs[0]["score"] >= TAU_GEN:
        gen = CiteGenerator().run(q, recs, k_gen=5, brain=brain)
        citing_sentence = gen.data["citing_sentence"]
        trace.log("S7", "CiteGenerator", "D6", "stub", gen.meta.get("brain"),
                  citing_sentence, "rule stub (+brain polish)")
    else:
        citing_sentence = rule_based_stub(recs[0]) if (recs and not abstained) else None

    return {"ok": True, "error": None, "meta": {}, "data": {
        "mode": mode.lower(), "recommendations": recs, "abstained": abstained,
        "citing_sentence": citing_sentence, "trace": trace.rows}}
```

**Termination & safety properties:**

- **The widen loop is bounded** by `widen_count < 2` (`max_widen=2`) → at most three prefetch passes; the FSM is acyclic otherwise. No infinite loops.
- **Every `run()` is wrapped** — an `ok=False` from any tool is logged and the driver either uses the degraded path (lazy-import miss) or short-circuits to `ABSTAIN` rather than raising.
- **Determinism:** with `use_brain=False`, the output is a pure function of `(raw, indices, thresholds)`. The brain is the *only* source of nondeterminism, and even it is clamped to legal sets.

---

## 6. Worked example — a manuscript sentence → recommended citations

This traces every decision firing on one real input, matching the brief's §5.4 example.

**Input**

```jsonc
{
  "context": "Recent transformer rerankers improve precision but are too slow for [CITATION].",
  "citing_title": "Efficient Two-Stage Citation Recommendation",
  "mode": "auto",
  "exclude_self": true
}
```

**Trace**

| State | Decision | Intermediate output inspected | Rule outcome | Result |
|---|---|---|---|---|
| **S0** `PARSE_CONTEXT` | — | raw context string; `[CITATION]` marker at span | mask marker → `[CIT]`; trim to ~200 chars | `Query{local_context:"Recent transformer rerankers improve precision but are too slow for [CIT].", citing_title:"Efficient Two-Stage Citation Recommendation"}` |
| **S1** `DETECT_MODE` | **D1** | `local_context` present, **11 words ≤ 60** | LOCAL | `mode=LOCAL`, brain proposes LOCAL, chosen **LOCAL**; `query_text` = masked context + title |
| **S2** `PREFETCH` | — | dense top-200 ∥ BM25 top-200 → RRF (k=60) | — | `rrf_top1 = 0.71`, `overlap_frac = 0.32`, `pool = 200` |
| **S3** `FILTER_KNOWN` | **D2** | candidate ids/titles vs citing paper; 3 arXiv version dups | drop self (title≈match), dedup versions | `dropped_self = 1`, `dropped_cited = 0`, pool → **196** |
| **S4** `COVERAGE_GATE` | **D3** | `rrf_top1 0.71 ≥ 0.40`, `pool 196 ≥ 30`, `overlap 0.32 ≥ 0.15` | **not fired** | proceed (no widen) |
| **S5** `RERANK_GATE` | **D4** | `margin = 0.71 − 0.68 = 0.03 < 0.05` | **ambiguous → rerank ON**, CE on top **Kr=100** | CE lifts `arxiv:1706.03762` (*Attention Is All You Need*) to **0.8123** |
| **S6** `DECIDE_ABSTAIN` | **D5** | `best = 0.8123 ≥ τ_abstain 0.35` | do **not** abstain | emit ranked list |
| **S7** `PRESENT` | **D6** (off) | `generate=false` | rule-based stub only | `"...too slow for inference (Vaswani et al., 2017)."` |

**Output (abridged)**

```jsonc
{
  "mode": "local",
  "recommendations": [
    {"paper_id": "arxiv:1706.03762", "title": "Attention Is All You Need",
     "score": 0.8123, "prefetch_score": 0.71, "reranked": true,
     "reason": "Context mentions transformer rerankers; seminal transformer paper."}
  ],
  "abstained": false,
  "citation_sentence_stub": "...too slow for inference (Vaswani et al., 2017).",
  "decisions": {
    "mode_router": "context present -> LOCAL",
    "rerank_used": true, "rerank_pairs": 100,
    "self_excluded": 1, "brain_used": false
  }
}
```

**What this shows:** the answer is *not* "embed → top-1." It is a five-decision reasoning chain — D1 routed to LOCAL on context length, D2 stripped the citing paper itself, D3 confirmed coverage was sufficient (so no wasted widen), **D4 detected an ambiguous 0.03 margin and spent the cross-encoder budget, which changed the top result**, and D5 confirmed the reranked top-1 cleared the confidence bar. Every step is in the trace.

### 6.1 Contrasting example — the abstain path firing

Input: a context sentence about a niche, post-2021 topic absent from the `arxiv-abstracts-2021` corpus.

| State | Decision | What fires |
|---|---|---|
| S1 / **D1** | LOCAL (short context) | — |
| S2 | RRF | `rrf_top1 = 0.31`, pool = 22, overlap = 0.09 |
| S4 / **D3** | **WIDEN fires** — `rrf_top1 0.31 < 0.40` AND `pool 22 < 30` AND `overlap 0.09 < 0.15` | N 200→500, +2 expansion keywords, re-fuse → still `rrf_top1 = 0.33`, pool 41; second widen 500→1000 → `rrf_top1 = 0.34`; `widen_count = 2` reached, loop stops |
| S5 / **D4** | margin 0.34−0.33 = 0.01 < 0.05 → rerank ON; best CE score = 0.29 | |
| S6 / **D5** | **ABSTAIN fires** — `best 0.29 < τ_abstain 0.35` | returns `{abstained:true, reason:"no candidate above confidence threshold (corpus = arXiv through 2021)", nearest: top3}` |

This is the trust-preserving behaviour the brief demands: rather than confidently returning a 0.29-scored wrong paper, the agent widened twice, still found nothing strong, and honestly abstained with the nearest three for transparency.

---

## 7. The optional LLM brain — bounded, validated, rule-fallback

The brain (`claude-opus-4-8`, Anthropic API) is the **only** non-deterministic element, and it is deliberately confined:

```
              ┌──────────────────────────────────────────────────────┐
   decision   │  Brain.propose(decision_id, context, legal) -> value │
   point Dx ──►   • context = compact dict of the intermediate       │
              │     outputs the rule sees (scores, pool stats, mode)  │
              │   • legal   = the CLOSED set the rule allows          │
              │   • returns a member of `legal`, ALWAYS               │
              └───────────────────────┬──────────────────────────────┘
                                      ▼
                       ┌──────────────────────────────┐
                       │  rule clamps proposal:        │
                       │  chosen = clamp(brain, bounds)│   rule wins on policy
                       │  log(rule, brain, chosen)     │
                       └──────────────────────────────┘
```

**Invariants:**

1. **Closed legal set per decision** — D1 `{LOCAL,GLOBAL,MIXED}`, D3 `next_N ∈ {200,500,1000,2000}`, D4 `Kr ∈ {25,50,100,200}` + `{on,off}`, D5 `{true,false}`, D6 `K_gen ∈ {1,5,10}`. The brain *cannot* emit anything outside these.
2. **Validation** — a reply outside `legal` (or any API error / timeout) is discarded; `propose()` returns the rule default. The FSM never blocks on the brain.
3. **Rule clamps and overrides** — the rule applies hard bounds *after* the brain (e.g. D5 `τ_hard=0.15` cannot be un-abstained; D2 exact self-cites always dropped; D3 `max_widen=2`). On any policy conflict, the rule wins.
4. **Auditability** — both `rule_value` and `brain_value` are logged on every decision row, so the diff is always visible.
5. **Privacy default** — brain **OFF** unless `use_brain=true` AND `ANTHROPIC_API_KEY` present. With the brain off, retrieval/rerank are entirely local, no manuscript text leaves the machine, and the Gradio toggle greys out with a tooltip. The privacy banner warns when enabling it sends manuscript text to an external API (ethics risk #6).

This "rule-default, brain-propose, rule-clamp" pattern is what lets the system advertise *agentic, LLM-assisted reasoning* while remaining **fully deterministic and offline-capable** by default — the brain improves marginal calls (mode disambiguation, expansion-keyword choice, conservative abstention) without ever being able to break a safety invariant.

---

## 8. Multi-step reasoning, tool usage, decision-making — mapped to the rubric

| Section-I.7 requirement | Where it lives in `CiteAgent` |
|---|---|
| **Multi-step reasoning** | 8-state FSM with a bounded **re-prefetch widen loop** (D3) — the agent revisits retrieval when coverage is thin instead of ranking blindly; up to three prefetch passes feeding filter → rerank → abstain. |
| **Tool usage** | 9 typed tools, uniform `run() -> dict`: `ContextParser`, `ModeDetector`, `DensePrefetch`, `BM25Prefetch`, `RRFFuse`, `KnownCiteFilter`, `CoverageGate`, `CrossRerank`, `DecideAbstain` (+ optional `CiteGenerator`). Each lazy-imports heavy deps and degrades to numpy/sklearn. |
| **Decision-making on intermediate outputs** | 5 mandatory decisions, each a predicate on the model's own output: D1 on query shape, D2 on the retrieved candidate set, D3 on retrieval-quality stats, D4 on the rank margin, D5 on the final calibrated score (+ optional D6 on top-1 confidence). |
| **Audit / explainability** | `ToolTrace` logs `(state, tool, decision, rule_value, brain_value, chosen, reason)` per step; surfaced in `decisions{}`/`trace[]` and the Gradio "Why this paper?" expander. |
| **Safety / calibration** | D2 self-cite exclusion (on by default), D5 confidence-threshold abstention with hard floor, D6 rule-based citation stub over a real `paper_id`, brain opt-in/clamped/rule-fallback. |
| **Robustness** | Full offline-fallback path (TF-IDF dense, sklearn BM25-lite, cosine rerank, no GPU/network); bounded loop guarantees termination; `ok=False` never crashes the FSM. |

---

## 9. Notes on determinism, privacy, and the offline guarantee

- **Determinism without the brain.** `recommend(..., use_brain=False)` is a pure function of input, indices, and thresholds. This is the default and the graded behaviour.
- **Privacy by default.** LOCAL context is *unpublished manuscript prose*. The core retrieval/rerank path makes **no network calls**. The brain is opt-in, OFF by default, auto-disabled without a key, and gated behind a per-request privacy banner. No raw-context logging when the brain is off (ethics risk #6).
- **Offline guarantee.** The whole agent imports and runs end-to-end with only `numpy`/`pandas`/`scikit-learn` against the `seed_corpus.jsonl` mini-corpus (`data/samples.py`) — `DensePrefetch` → TF-IDF + sklearn NN, `BM25Prefetch` → sklearn BM25-lite, `CrossRerank` → sklearn cosine, brain → rule-only, metrics → pure-numpy `evaluate_ir` (+MAP). Heavy deps are lazy-imported inside each `run()`.
- **Reference design fidelity.** The PREFETCH (dense + BM25 + RRF) → gated RERANK → ABSTAIN backbone reproduces SciLit's Prefetch+Rerank architecture and HAtten's local-context masking (200 chars around the marker), wrapped in the agentic FSM that adds mode routing, self-cite filtering, coverage-aware widening, and calibrated abstention on top.

---

### Cross-references
- Trainable core (context → cited-paper bi-encoder, MNRL on real citation edges; optional cross-encoder reranker): see the trainable-model section / `training/train_retriever.py` + `training/train_reranker.py`.
- Serving (`POST /recommend`, `/related/{id}`, `/healthz`, Gradio, CLI `citerec`): see the deployment section / `api/`.
- Verified ids & licenses (corpus `gfissore/arxiv-abstracts-2021` CC0; `BAAI/bge-small-en-v1.5` MIT; `cross-encoder/ms-marco-MiniLM-L6-v2` Apache-2.0; `malteos/scincl` MIT; `allenai/specter2_base` Apache-2.0; research-only: `allenai/scirepeval` ODC-BY, `allenai/scibert_scivocab_uncased` no-license): see the verified stack table in `docs/DESIGN_BRIEF.md`.
