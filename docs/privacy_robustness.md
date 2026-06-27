# P09 — Citation Recommendation System — Data Privacy & Model Robustness

> **Section I.9** of the NLP-in-Industry final assignment (project **P09 — Citation Recommendation System**).
> Author: **Le Dinh Minh Quan**, student **23127460**.
> Companion to the [Design Brief](./DESIGN_BRIEF.md) (single source of truth for verified HF ids, the Prefetch→Rerank architecture, the agent FSM with decisions D1–D5, deployment, and metrics).
> Reference systems: **SciLit** (ACL 2023 demo, [arXiv:2306.03535](https://arxiv.org/abs/2306.03535)) and **Local Citation Recommendation with HAtten** (ECIR 2022, [arXiv:2112.01206](https://arxiv.org/abs/2112.01206)).

This document covers two concerns that are unusually sharp for a citation-recommendation tool:

1. **Data privacy** — the LOCAL input is, by definition, **unpublished manuscript text**. A user types a sentence from a paper they are still writing. That prose is pre-publication intellectual property; leaking it to a third party can compromise priority, peer review, or commercial confidentiality. The system is therefore engineered so that **the entire core retrieval/rerank path runs locally with no network egress**, and the only component that can transmit text off-box — the optional LLM "brain" — is **opt-in and OFF by default**.
2. **Model robustness** — citation recommendation is open-world. Queries arrive that are out-of-domain (non-arXiv, non-STEM), noisy, truncated, adversarially worded to surface a clique of papers, or simply do not warrant any citation at all. The system must degrade gracefully and, critically, must be willing to **say "no confident citation"** rather than fabricate one. The headline robustness mechanism is the **abstain gate (decision D5)**, backed by self-citation/duplicate filtering and a fully offline graceful-degradation path.

---

## Part A — Data Privacy

### A.1 Threat model: what is sensitive and who could see it

| Asset | Sensitivity | Where it lives | Primary threat |
|---|---|---|---|
| **LOCAL `local_context`** (manuscript passage around the `[CITATION]` marker) | **High** — unpublished, pre-priority | Client → API request body → in-memory `Query` | Egress to an external LLM API; logging to disk; retention |
| **`citing_title` / `citing_abstract`** | Medium–High — may reveal an unpublished paper's topic and claims | Same as above | Same as above |
| **`already_cited_ids`** | Low–Medium — reveals what the author has read / plans to cite | Request body | Inference about research direction |
| **Recommendation output** (`paper_id`, public title/abstract/snippet) | **None** — all candidates are already-public corpus papers (`gfissore/arxiv-abstracts-2021`, CC0-1.0) | Response body | — |
| **API key** (`ANTHROPIC_API_KEY`) | High (credential) | Server env only | Never echoed to client; never logged |

The key asymmetry: **outputs are public, inputs are private.** The corpus is public arXiv metadata, so recommended papers carry no privacy risk. The risk is entirely on the **query side**, and almost entirely on the LOCAL `local_context` field.

### A.2 The core path is fully local by construction

The default pipeline — `S0 PARSE_CONTEXT → S1 DETECT_MODE → S2 PREFETCH → S3 FILTER_KNOWN → S4 COVERAGE_GATE → S5 RERANK_GATE → S6 DECIDE_ABSTAIN → S7 PRESENT` — performs **zero outbound network calls**. Every stage runs on local compute:

| Stage | Tool | Component | Network? |
|---|---|---|---|
| S0 | `ContextParser` | regex/normalization (marker → `[CIT]`, trim ~200 chars) | No |
| S1 | `ModeDetector` (D1) | length/marker heuristics | No |
| S2 | `DensePrefetch` | `BAAI/bge-small-en-v1.5` (MIT) embedding + local **FAISS** index | No |
| S2 | `BM25Prefetch` | `rank_bm25` over local title+abstract | No |
| S2 | `RRFFuse` | reciprocal-rank fusion (k=60), pure numpy | No |
| S3 | `KnownCiteFilter` (D2) | id / title-similarity / version checks | No |
| S4 | `CoverageGate` (D3) | threshold arithmetic | No |
| S5 | `CrossRerank` (D4) | `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache-2.0), local | No |
| S6 | `DecideAbstain` (D5) | threshold arithmetic | No |
| S7 | `PRESENT` | rule-based `(Author, Year)` stub | No |
| S7 | `CiteGenerator` (D6) **brain** | `claude-opus-4-8` via Anthropic API | **Yes — opt-in, OFF by default** |

The model weights are downloaded once at index-build / container-build time (or baked into the Docker image and HF Space), after which inference is local. **All heavy dependencies are lazy-imported** (per Design Brief §6) — the package imports and serves with only `numpy`/`pandas`/`scikit-learn`, which means there is no transitive network requirement at request time.

> **Network egress only ever happens through one door:** the optional brain (`agent/llm_orchestrator.py` → `Brain.propose`). Everything else is local. This is the single fact that makes the privacy story auditable: there is exactly one `import anthropic` and exactly one network call site to review.

### A.3 The optional LLM brain: opt-in, OFF by default

The brain (`claude-opus-4-8`) is the only component that can transmit manuscript text off-box. Per the Design Brief it is governed by four hard rules:

1. **OFF by default.** `CiteAgent.recommend(..., use_brain: bool = False)`. The API `options.use_brain` defaults to `false`; the CLI exposes `--brain/--no-brain` defaulting to `--no-brain`.
2. **Auto-disabled without a key.** When `ANTHROPIC_API_KEY` is unset the brain cannot initialize: the Gradio toggle greys out (with a tooltip), `decisions.brain_used` is forced to `false`, and the agent runs deterministic rule-only decisions with a template `(Author, Year)` stub. The HF Space and demo Docker image ship **without** a key, so the public demo runs entirely on the permissive local path (Design Brief §6).
3. **Per-request consent.** Enabling the brain in the UI surfaces a **privacy banner** (see A.6) that explicitly states manuscript text will be sent to an external API; the user must opt in per session/request.
4. **Constrained role.** The brain may only **propose a value from a closed legal set** at a decision point (`Brain.propose(decision_id, context, legal)`); rules clamp it to bounds and win on policy disagreement. It **never sources a `paper_id`** and **never generates when the agent has abstained** (D6 is gated on D5). So even when on, the brain cannot fabricate a citation target — only polish phrasing of a sentence over papers the local retriever already selected.

**What the brain receives when on.** To minimize what crosses the boundary, the brain is sent only the **minimal decision context** needed for the specific decision — e.g. for D6 generation: `local_context`, ≤3 keywords, and the top-K *public* cited abstracts. It is **not** sent `already_cited_ids` or any field a decision does not require. The closed-legal-set contract means the brain's *output* is a label/short text, not a free-text dump of the query.

### A.4 Logging and data minimization

| Setting | Brain OFF (default) | Brain ON (opt-in) |
|---|---|---|
| Raw `local_context` logged | **Never** | Never to disk; redacted in traces |
| Raw `citing_abstract` logged | **Never** | Never |
| `ToolTrace` contents | decision ids, rule/brain/chosen **values**, thresholds, timings — **no raw query text** | same (text redacted) |
| Request body persisted | No | No |
| Retention | none (in-memory per request) | none locally; external API governed by Anthropic's terms — disclosed in banner |

Concrete minimization rules implemented across `agent/state.py` (`ToolTrace.log`) and `logging_utils.py`:

- **No raw-context logging when the brain is off.** Traces record *decisions and scores*, not prose. `ToolTrace.log(state, tool, decision, rule_value, brain_value, chosen, reason)` stores the **decision outcome** (e.g. `mode=LOCAL`, `rerank_used=true`, `rerank_pairs=100`, `abstained=false`), never the `local_context` string.
- **Minimization at parse time.** `ContextParser` (S0) trims `local_context` to ~200 chars and masks the citation marker to `[CIT]` *before* it reaches any downstream tool — the masked, trimmed form is the only thing that flows through the FSM, shrinking the attack surface even within the process.
- **PII handling.** Academic manuscript prose can incidentally contain author names, affiliations, acknowledgements, grant numbers, or unpublished data. Because the core path is local and nothing is persisted, incidental PII never leaves the process or hits disk. The recommendation output contains only *public* corpus fields (`paper_id`, public title/abstract/snippet) — never echoes of the input.
- **Credential hygiene.** `ANTHROPIC_API_KEY` is read from the server environment only; it is never returned in any response, never written to a trace, and never surfaced in `/version` or `/healthz`.

### A.5 Privacy by API surface

The deployment endpoints (Design Brief §6) are designed so that no endpoint persists or forwards query text:

- `POST /recommend` — stateless; processes the request in-memory and returns. `decisions.brain_used` truthfully reports whether anything left the box. The response never reflects the raw input back beyond the rule-based `citation_sentence_stub` (which the user already supplied locally).
- `GET /healthz` / `GET /version` — operate only on index/model metadata (`index_version`, `model_version{}`, `n_papers`, `degraded_mode`); they take **no query input** and expose no key.
- `GET /related/{paper_id}` — takes a **public corpus id**, not manuscript text; carries no private-input risk.

### A.6 Consent banner (Gradio UI)

The UI shows a persistent privacy banner; the `use_brain` toggle is greyed out (with tooltip) whenever `ANTHROPIC_API_KEY` is unset. Indicative copy:

> **Your manuscript text stays on this machine.** Citation search and reranking run fully locally — nothing you type is uploaded or stored. The optional **AI brain** is **off by default**; turning it on sends the highlighted passage and the candidate abstracts to an external LLM API (Anthropic) to polish a draft citation sentence. The brain never chooses which paper to cite — the local model does. Leave it off to keep everything on-device.

The banner makes the privacy trade-off explicit at the point of decision, satisfying informed, per-request consent.

### A.7 Privacy summary

| Property | Guarantee |
|---|---|
| Core retrieval + rerank | 100% local, no network egress |
| Manuscript text off-box | Only via brain, which is **opt-in, OFF by default**, auto-disabled without key |
| Raw-context logging | **None** when brain off; redacted always |
| PII / pre-publication leakage on default path | Impossible — nothing leaves the process or hits disk |
| Output privacy risk | None — all outputs are already-public CC0 corpus papers |
| Consent | Per-request banner + greyed toggle without key |

---

## Part B — Model Robustness

Citation recommendation is an **open-world retrieval** problem: the system cannot assume the query is in-domain, well-formed, well-intentioned, or even citation-worthy. Robustness here means doing something *sensible and honest* on every one of these off-distribution inputs. The unifying principle is **"suggest, never assert"** — the system returns verifiable `paper_id`s with snippets, abstains when unsure, and never auto-inserts a citation.

### B.1 Failure modes and mitigations

| # | Failure mode | What goes wrong | Mitigation (mechanism) |
|---|---|---|---|
| R1 | **Out-of-domain input** (non-arXiv, non-STEM, e.g. humanities/legal/non-English prose) | Encoder (`bge-small`/`scincl`/`specter2`) and corpus skew STEM/English → low-quality or misleading top-K | Low retrieval scores trip the **coverage gate (D3)** then the **abstain gate (D5)**; UI/`index_version` banner states scope = "arXiv through 2021"; per-category Recall reported; never deployed cross-discipline without re-eval (Design Brief §8 risk #9) |
| R2 | **Noisy / very short context** (a 3-word fragment, OCR garble, half a sentence) | Embedding is uninformative; BM25 has too few terms → diffuse, low-confidence pool | `ModeDetector` (D1) routes ultra-short context appropriately; `CoverageGate` (D3) fires on `pool_size < 30` or `overlap_frac < 0.15` and **WIDENs** (N 200→500→1000, ≤3 query-expansion terms, re-fuse, loop ≤ `max_widen=2`); if still weak → **abstain** (D5) |
| R3 | **Adversarial self-citation gaming** | Author phrases context to surface their own work; GLOBAL trivially returns the citing paper itself | `KnownCiteFilter` (D2) with `exclude_self` **ON by default**: drops id match, near-exact title (cos ≥ 0.95 + author overlap), and same arXiv-base versions; caps same-author fraction; logs self-recommendation rate (Design Brief §8 risk #2) |
| R4 | **Missing-citation false confidence** | The sentence has no good citation in the corpus, but a ranked list is always returned → user inserts a wrong/forced citation | **Score-threshold abstain (D5)**: if `best < τ_abstain` (LOCAL 0.35, GLOBAL 0.25) or all top within `τ_flat`, return `{abstained:true, reason, nearest:top3}` instead of forcing top-k; system suggests, never auto-inserts (Design Brief §8 risk #4) |
| R5 | **Duplicate / near-duplicate candidates** | Multiple arXiv versions or re-uploads of the same paper crowd the list | `KnownCiteFilter` (D2) dedups by `(title, authors)` keeping highest RRF; same-arXiv-base-version collapse |
| R6 | **Hallucinated citation sentence** | The (optional) brain fabricates a sentence or misattributes a claim | Default stub is **rule-based** `(Author, Year)` over a real `paper_id`; brain only *polishes phrasing*, never sources the id; brain text labelled "draft — verify"; D6 gated on D5 so it never generates after an abstain (Design Brief §8 risk #5) |
| R7 | **Citation cartels / coordinated gaming** | Wording tuned to repeatedly surface a clique; internal scores reverse-engineerable | Treat outputs as suggestions; rate-limit; log query patterns; don't expose raw internal scores publicly; diversity constraints (Design Brief §8 risk #7) |
| R8 | **Popularity / Matthew-effect bias** | dense+BM25 over-rank highly-cited papers, burying niche/new work | Report head-vs-tail Recall separately; optional popularity-debiasing (down-weight by log citation count); long-tail coverage reporting (Design Brief §8 risk #1) |
| R9 | **Recency / coverage gap** | Corpus ends 2021, arXiv-only → genuinely correct post-2021 or non-arXiv citations are unreachable | Display `index_version` + snapshot date + "corpus = arXiv through 2021" banner; blue/green re-embed; abstain rather than substitute a wrong in-corpus paper; never claim exhaustiveness (Design Brief §8 risk #3) |
| R10 | **Dependency / GPU absence at runtime** | torch/faiss/sentence-transformers/transformers/datasets unavailable, or no GPU | **Graceful degradation** to a numpy/pandas/sklearn path (B.4) — the package still imports, serves, and returns ranked results |
| R11 | **Index/encoder dimension mismatch** | Serving a 384-d query against a 768-d index (or vice-versa) silently returns garbage | `/healthz` refuses to serve on `embedding_dim != index_dim`; `vector_store.py` guards the mismatch at load (Design Brief §6) |

### B.2 The abstain gate (D5) — the headline robustness mechanism

The single most important robustness property is the system's willingness to **return nothing rather than something wrong**. This directly counters R4 (false confidence) and is the safety net for R1/R2/R9 (out-of-domain, noisy, out-of-snapshot).

`DecideAbstain.run(cands, mode, tau_abstain, tau_hard=0.15, tau_gap=0.20, brain=None)` implements decision **D5**:

- **Predicate:** `best = max final score`; `abstain = best < τ_abstain` (LOCAL **0.35**, GLOBAL **0.25**) **OR** all top candidates within `τ_flat` of each other (no clear winner).
- **On abstain:** return `{"abstained": true, "reason": ..., "nearest": top3}` — the user still sees the three nearest papers (with snippets) for transparency, flagged as low-confidence rather than presented as recommendations.
- **On proceed:** return the ranked list, truncated where the score drops by more than `τ_gap`.
- **Brain bound (safety):** the brain may set `abstain ∈ {true, false}` *but* **cannot un-abstain below the hard floor `τ_hard = 0.15`** — it may only abstain *more* conservatively, never override a low-confidence result into a confident one. This makes the abstain decision **monotone-safe**: the optional LLM can only make the system more cautious, never more reckless.

> **Why this is a robustness property, not just a feature.** Most retrieval systems are forced to return their top-k. For citation recommendation that is actively harmful: a forced top-1 on an out-of-domain or citation-free sentence produces a *plausible-looking but wrong* citation, which a hurried author may insert. The abstain gate converts "always wrong-but-confident" into "honestly uncertain," which is the correct behaviour for a writing-assistant whose suggestions a human will trust.

### B.3 Self-citation and duplicate filtering (D2)

`KnownCiteFilter` (decision **D2**, state S3) hardens the system against gaming (R3) and clutter (R5):

- **Self-citation** — a candidate is a self-cite if `c.paper_id` matches the citing id, **or** title cosine ≥ **0.95** with author overlap, **or** same arXiv base version. Self-cites are **always dropped** (`exclude_self` on by default). This blocks the trivial GLOBAL attack (a paper "citing" itself) and the LOCAL attack (an author wording context to surface their own prior work).
- **Already-cited** — `c.paper_id ∈ already_cited_ids` is dropped *unless* `GLOBAL AND show_existing` (then kept and flagged as "reinforcing").
- **Deduplication** — collapse by `(title, authors)`, keeping the highest-RRF instance, so multiple arXiv versions don't dominate.
- **Auditability** — `meta={"dropped_self": k, "dropped_cited": m}` and a logged self-recommendation rate make gaming visible.
- **Brain bound:** the brain may only suggest which already-cited papers to *keep* as "reinforcing" from the closed set of current ids; **the rule still removes exact self-cites** regardless of what the brain proposes.

### B.4 Offline graceful-degradation path (a robustness property)

Per Design Brief §9, the package must **import and run end-to-end with only `numpy`/`pandas`/`scikit-learn`** — no torch, faiss, sentence-transformers, transformers, datasets, or anthropic, and **no network**. This is not merely a convenience; it is an availability/robustness guarantee (R10): the system never hard-fails because a heavy dependency or GPU is missing.

| Component | Full path | Degraded fallback |
|---|---|---|
| Corpus | `gfissore/arxiv-abstracts-2021` (~2.0M, CC0) | `data/samples.py` → `seed_corpus.jsonl` (~46 NLP papers with hand-set citation graph + local-context sentences) |
| Dense retriever (`DensePrefetch`) | `bge-small`/`scincl` + **FAISS** | sklearn `TfidfVectorizer` + cosine nearest-neighbour |
| Lexical (`BM25Prefetch`) | `rank_bm25` | sklearn BM25-lite over title+abstract |
| Reranker (`CrossRerank`) | `ms-marco-MiniLM-L6-v2` cross-encoder | **identity reranker** = sklearn cosine over (context, candidate) TF-IDF vectors |
| Brain | `claude-opus-4-8` | auto-disabled → deterministic rule-only decisions + template `(Author, Year)` stub, `decisions.brain_used=false` |
| Metrics | `evaluate_ir` (+MAP) on real held-out edges | same `evaluate_ir` over the seed corpus's hand-set citation edges, pure numpy |

The fallback is **TF-IDF dense + identity reranker over the offline seed corpus** — the FSM, all five decisions (D1–D5), the abstain gate, the self-cite filter, and the API/CLI all continue to function. Quality is lower, but **behaviour is identical and honest**: the same thresholds, the same abstain logic, the same `decisions.fallback` flag in the response so callers know they are on the degraded path.

> **Honest data note (carried from the brief):** `gfissore/arxiv-abstracts-2021` has **no citation edges** — it is only the candidate pool / offline base. Real supervision comes from `allenai/scirepeval` cfg `cite_prediction` (GLOBAL, **ODC-BY — research-only for redistribution**) and `saier/unarXive_citrec` (LOCAL, CC-BY-SA-4.0). For arXiv-anchored LOCAL pairs we **synthesize** weak-labelled pairs (clearly marked, warm-up only) and **evaluate on real held-out edges**. The shippable default model path stays license-clean: corpus **CC0**, `bge-small` **MIT**, `ms-marco-MiniLM-L6-v2` **Apache-2.0**, `scincl` **MIT**, `specter2_base` **Apache-2.0**; research-only ids (`scirepeval` ODC-BY, `allenai/scibert_scivocab_uncased` no-license) are flagged and kept out of any redistributable artifact.

### B.5 Worked robustness scenarios

| Scenario | Input | FSM behaviour | Outcome |
|---|---|---|---|
| **Out-of-domain** | A sentence of literary criticism (non-STEM) | D2 keeps pool, D3 widens once, all scores low | D5 `best < 0.35` → **abstain**, shows `nearest:top3` flagged low-confidence |
| **Noisy/short** | `"as shown in [CITATION]"` (4 words) | D1 → LOCAL; D3 fires on small pool, widens to N=500 | If a confident match emerges → list; else **abstain** |
| **Self-citation attack** | Context engineered to match the author's own unpublished paper | D2 drops it (title cos ≥ 0.95 + author overlap) | Self-cite removed; `dropped_self=1` logged |
| **Citation-free sentence** | A purely methodological "we used Python 3" line | Pool diffuse, no winner | D5 `τ_flat` triggers → **abstain** ("no strong candidate") |
| **No GPU / no torch** | Any valid query, degraded host | TF-IDF prefetch + identity rerank over seed corpus | Ranked list returned, `decisions.fallback="offline"` |
| **Index dim mismatch** | 384-d encoder vs 768-d index | `/healthz` check `embedding_dim != index_dim` | **Refuses to serve** — fails safe, no garbage results |

### B.6 Robustness summary

| Property | Mechanism | Guards against |
|---|---|---|
| Honest uncertainty | Abstain gate D5 (`τ_abstain` LOCAL 0.35 / GLOBAL 0.25; hard floor `τ_hard=0.15`) | R1, R2, R4, R9 |
| Anti-gaming | Self-cite filter D2 (`exclude_self` on by default), same-author cap | R3, R7 |
| De-cluttering | Dedup by `(title, authors)` | R5 |
| No hallucinated sources | Rule-based stub; brain polishes only, gated on D5 | R6 |
| Bias visibility | Head/tail Recall, popularity-debiasing option, per-category Recall | R8 |
| Scope honesty | `index_version` + snapshot banner; abstain over wrong substitute | R9 |
| Always-available | numpy/pandas/sklearn fallback over offline seed corpus | R10 |
| Fail-safe serving | `/healthz` dim-mismatch refusal | R11 |
| Monotone-safe brain | Brain can only abstain *more*, clamps win on disagreement | R4, R6 |

---

## Part C — Cross-cutting design principles

1. **Suggest, never assert.** Every recommendation is a verifiable public `paper_id` + snippet; the system never auto-inserts a citation and abstains when unsure. This is simultaneously a *privacy* property (outputs reveal nothing private) and a *robustness* property (no forced false confidence).
2. **One door for egress.** The only network call site is the optional brain; reviewing privacy reduces to auditing one constrained, off-by-default component.
3. **Fail safe, fail honest.** On dependency loss → degrade to the local sklearn path; on dimension mismatch → refuse to serve; on low confidence → abstain. No failure mode produces a confident-but-wrong citation.
4. **The brain can only make things safer.** It proposes from closed legal sets, is clamped by rules, never sources ids, never generates after an abstain, and cannot un-abstain below the hard floor.

These two concerns reinforce each other: the local-by-default architecture that protects unpublished manuscripts is the same architecture that keeps the system available and deterministic when external services or GPUs are absent.
