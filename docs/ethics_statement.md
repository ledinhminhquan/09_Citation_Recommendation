# P09 — Citation Recommendation System — Ethics & Responsible AI

> Section-I.11 of the NLP-in-Industry final assignment (project P09).
> Author: Le Dinh Minh Quan — student 23127460.
> System under review: the `citerec` package — a SciLit/HAtten-style **Prefetch → Rerank** citation recommender (dense `BAAI/bge-small-en-v1.5` + BM25 `rank_bm25` fused by RRF → gated cross-encoder `cross-encoder/ms-marco-MiniLM-L6-v2` → self-citation/duplicate filter → abstain gate), operating in **LOCAL** (citation-context sentence → cited paper) and **GLOBAL** (query paper → reference set) modes over the CC0 corpus `gfissore/arxiv-abstracts-2021`.

This document is the responsible-AI counterpart to the engineering plan in `DESIGN_BRIEF.md`. It states who the system is meant to help, who could plausibly be harmed, the bias and fairness risks that are specific to *citation* (rather than generic search), how non-technical stakeholders can understand and challenge a recommendation, the dual-use/misuse surface, and a consolidated risk → mitigation table that the implementation is held to.

---

## 1. Intended use and scope

**Intended use.** `citerec` is a **discovery and recall aid** for scientific writing and reviewing. It *suggests* candidate papers to cite, each with a verifiable `paper_id`, title, authors, year, a retrieved snippet, and a short human-readable `reason`. It is explicitly **not** an autocite tool: the system never inserts a citation into a document, never asserts that a paper *was* read, and never claims its result set is exhaustive.

**In-scope tasks** (from §1 of the brief):

| User | Job-to-be-done | Mode |
|---|---|---|
| Author drafting a manuscript | "I wrote a claim — suggest the citation that belongs here." | LOCAL |
| Researcher doing related-work | "Given my abstract, what should I be citing that I missed?" | GLOBAL |
| Reviewer / editor | "Is this reference list complete? What obvious citations are absent?" | GLOBAL |
| Lit-review / discovery | "More papers like this one." | GLOBAL (`/related`) |

**Out-of-scope / not validated.** Deciding *whether* a sentence is true; judging research quality or "impact"; ranking authors or institutions; any automated decision with consequences for a person (hiring, funding, promotion, grading). The corpus snapshot ends in **2021** and is **arXiv-only**, so the system is not a complete bibliographic index and must not be presented as one (see §3 of the brief, Risk 3).

---

## 2. Who benefits vs who could be harmed

### 2.1 Who benefits

- **Authors / researchers** — faster time-to-find-citation, fewer accidentally-missed prior works, and a lower barrier for early-career or non-native-English writers who do not yet know a subfield's canon. The abstain gate (§D5) protects them from being handed a confident-looking but wrong citation.
- **Reviewers and editors** — a *completeness check*: the GLOBAL mode surfaces obvious references that are absent from a submission's bibliography, supporting (not replacing) editorial judgement.
- **Accessibility of the literature** — RRF fusion of a lexical (BM25) and a dense (citation-fine-tuned bi-encoder) signal recovers papers that pure keyword search misses, which disproportionately helps people searching outside their primary expertise or in a second language.
- **Reproducibility of the field** — surfacing the snippet + abstract *before* a citation is added nudges users toward citing what they have actually verified.

### 2.2 Who could be harmed (and how)

- **Authors of niche, new, or lightly-cited work** — if the model entrenches popularity (Matthew effect), their relevant papers are buried below the field's most-cited works, costing them visibility and citations they are due. This is the single most important fairness risk for a *citation* recommender and is treated first in §3.
- **Researchers outside STEM / English / arXiv** — the corpus and the domain encoders (`malteos/scincl`, `allenai/specter2_base`) are CS/STEM- and English-heavy; humanities, non-English, and non-arXiv venues are under-served and can be silently mis-served if the scope limit is not displayed.
- **Authors of unpublished manuscripts** — the LOCAL context is pre-publication prose. If it is transmitted to an external LLM, the user's unpublished ideas could leak. The brain is therefore **opt-in and OFF by default**, and the core retrieval/rerank path runs with no network access.
- **The scholarly record itself** — at scale, a recommender that systematically over-suggests a clique of papers (citation cartels) or the citing author's own work (self-citation gaming) can distort citation counts that downstream actors treat as a quality signal.
- **Readers downstream of "citation laundering"** — if authors cite suggestions without reading them, factual misattribution propagates into the literature.

The design principle that follows from this list: **the system suggests, a human decides, and every suggestion is verifiable.**

---

## 3. Bias and fairness risks (citation-specific)

Generic retrieval fairness concerns apply, but citation recommendation has its own failure modes because the *training signal is the citation graph itself*, which already encodes the field's inequities.

### 3.1 Popularity bias / Matthew effect (entrenching highly-cited papers)

Both BM25 (more occurrences of a popular paper's terminology) and a dense encoder fine-tuned on **real citation edges** (`allenai/scirepeval` `cite_prediction`; the cited paper is the positive) will over-rank already-highly-cited papers, because those papers appear as the positive far more often. Recommending them then earns them more citations — a self-reinforcing feedback loop ("the rich get richer") that buries niche and recent work.

**Mitigations (Risk 1):**
- Report the **citation-count distribution** of recommendations and **long-tail coverage**, and evaluate **head-vs-tail Recall separately** (a single aggregate Recall@K hides tail collapse).
- Offer an optional **popularity-debiasing** re-weight that down-weights a candidate by `log(1 + citation_count)` so the score reflects contextual fit, not fame.
- The abstain gate (§D5) is a fairness tool too: forcing a top-k answer when no good *contextual* match exists is exactly when the model falls back to "just recommend something famous."

### 3.2 Self-citation gaming

GLOBAL mode trivially returns the citing paper itself; LOCAL context can be phrased to surface the author's own work.

**Mitigations (Risk 2):** `exclude_self` is **ON by default** (drop on id match, title cosine ≥ 0.95 + author overlap, or same arXiv base-version — see D2 / `KnownCiteFilter`); cap the same-author fraction in a result set; and **log the self-recommendation rate** as a monitored metric.

### 3.3 Citation cartels / coordinated gaming

If the scoring signals are reverse-engineered, wording can be tuned to repeatedly surface a clique of papers.

**Mitigations (Risk 7):** treat outputs as suggestions only; rate-limit; log query patterns for anomaly detection; **do not expose raw internal scores** in a way that invites optimization-against; and apply diversity constraints in the presented list.

### 3.4 Domain and language bias (STEM / English / arXiv)

`gfissore/arxiv-abstracts-2021` is arXiv-only; `scincl` and `specter2` are CS-heavy; supervision sets (`cite_prediction`, `saier/unarXive_citrec` — CS-only) skew the same way. The system is therefore weak for humanities, social science, non-English, and non-arXiv venues.

**Mitigations (Risk 9):** state the scope limits prominently; report **per-category Recall**; and **do not deploy cross-discipline without re-evaluation** on that discipline's held-out edges.

### 3.5 Provenance / license-hygiene fairness

Using non-permissive sources would be a fairness/consent problem against the corpora's licensors. The shippable path is kept license-clean.

**Mitigations (Risk 10):** the default path uses only permissive assets — corpus `gfissore/arxiv-abstracts-2021` **CC0-1.0**, retriever `BAAI/bge-small-en-v1.5` **MIT** (and 768-d alternatives `malteos/scincl` **MIT**, `allenai/specter2_base` **Apache-2.0**), reranker `cross-encoder/ms-marco-MiniLM-L6-v2` **Apache-2.0**. **Research-only assets are quarantined out of any redistributable model:** `allenai/scirepeval` (**ODC-BY**, S2ORC/S2AG terms → research-only for redistribution), `saier/unarXive_citrec` (**CC-BY-SA-4.0**, used for training but its share-alike terms tracked), `copenlu/citeworth` (**CC-BY-NC-4.0 → research-only**, never on a commercial path), and the unlicensed bases `allenai/scibert_scivocab_uncased` and `sentence-transformers/specter` (**no license tag → research-only until confirmed**).

---

## 4. Explainability for non-technical stakeholders

A citation suggestion is only trustworthy if an author, reviewer, or editor with no ML background can see *why* it was made and can overrule it. `citerec` makes every recommendation auditable through four surfaced artifacts:

| Artifact | What the user sees | Why it builds trust |
|---|---|---|
| **`reason` field** | One plain-language sentence, e.g. *"Context mentions transformer rerankers; seminal transformer paper."* | Connects the suggestion to the user's own text in words, not vectors. |
| **Snippet + abstract** | A retrieved snippet from the candidate plus its abstract, shown **before** citing | Lets the user verify the paper actually supports the claim — the antidote to citing-without-reading. |
| **Scores** | `prefetch_score`, final `score`, and `reranked: true/false` per candidate | Distinguishes "fused-retrieval guess" from "cross-encoder-confirmed," and signals confidence honestly. |
| **Decision trace** (`decisions{}` + `timings_ms`) in the "Why this paper?" expander | The FSM's choices: `mode_router`, `bm25_used`, `rrf`, `rerank_used`, `rerank_pairs`, `self_excluded`, `brain_used`, `fallback`, plus per-stage latency | Makes the pipeline legible and debuggable; nothing is a black box. |
| **Abstain** | An explicit *"no strong candidate"* response (D5; `τ_abstain` LOCAL 0.35 / GLOBAL 0.25) instead of a forced top-k | The system admits uncertainty rather than fabricating confidence — the most important honesty signal. |

**Scores are presented as relative confidence within a single `index_version`, never as absolute ground truth**, and the privacy/scope banners (corpus = arXiv through 2021; brain sends text to an external API) are shown in the Gradio UI so a non-technical user is not misled about coverage or data flow.

The optional LLM **brain** (`claude-opus-4-8`) does not undermine this: by policy it may only **propose a value from a closed legal set** at decision points D1–D6, rules clamp it to bounds and win on disagreement, and it is OFF by default. It can *polish phrasing* of a citation-sentence stub but **never sources a `paper_id`** — every recommended id comes from the deterministic retrieval path.

---

## 5. Misuse, dual-use, and academic integrity

**Citation laundering / citing without reading.** The clearest misuse is treating a suggestion as a license to cite a paper the author never opened. This degrades the scholarly record (misattributed claims) and the author's own integrity.

**Mitigations (Risks 4, 5, 8):**
- **Suggestions, not auto-insert** — the system returns a ranked list and a *draft* `(Author, Year)` stub; it never edits the manuscript.
- **Show snippet + abstract before citing** — verification material travels with every suggestion, and the UI positions the tool as a *discovery/recall aid that requires human verification.*
- **Abstain gate** — when nothing clears `τ_abstain` the system returns "no strong candidate" plus the nearest three for inspection, rather than manufacturing a confident citation. The hard floor `τ_hard = 0.15` cannot be overridden upward by the brain (it may only abstain *more* conservatively).
- **Rule-based citation sentences by default** — the default stub is a deterministic `(Author, Year)` over a real `paper_id`; the brain only polishes wording and its text is labelled **"draft — verify"** so a fabricated or misattributed sentence cannot slip in unflagged (Risk 5).
- **Privacy by construction** — LOCAL context is unpublished prose; the brain is **opt-in, OFF by default**, retrieval/rerank are fully local with **no network on the core path**, the toggle **auto-disables without `ANTHROPIC_API_KEY`**, and raw context is **not logged when the brain is off** (Risk 6).
- **Anti-gaming hygiene** — rate-limiting, query-pattern logging, no exposure of raw internal scores, and self-recommendation-rate monitoring (Risks 2, 7).

---

## 6. Consolidated risk → mitigation table

This is the authoritative responsible-AI control table for P09 (expanded from §8 of the brief). Each control is implemented in the named module/function or surfaced in the API/UI.

| # | Risk | Why it matters | Mitigation (where enforced) |
|---|---|---|---|
| 1 | **Popularity / Matthew-effect bias** | Dense + BM25 over-rank highly-cited papers → feedback loop buries niche/new work | Report citation-count distribution + long-tail coverage; optional popularity-debiasing (down-weight by `log(1+citations)`); **evaluate head-vs-tail Recall separately** (`training/metrics.py`, `analysis/error_analysis.py`) |
| 2 | **Self-citation gaming** | Authors phrase context to surface own work; GLOBAL trivially returns the citing paper | `exclude_self` **ON by default** (id / near-dup title ≥0.95 + author overlap / same arXiv-base version); cap same-author fraction; log self-recommendation rate (D2 `KnownCiteFilter`) |
| 3 | **Coverage & recency** | `arxiv-abstracts-2021` ends 2021, arXiv-only (no post-2021, no non-arXiv venues/books) | Display `index_version` + snapshot date; banner "corpus = arXiv through 2021"; blue/green re-embed; never claim exhaustiveness (`/version`, Gradio banner) |
| 4 | **Missing-citation false confidence** | Always returns a ranked list even when no good citation exists | **Score-threshold abstain** ("no strong candidate") instead of forced top-k; always return verifiable `paper_id` + snippet; suggest, never auto-insert (D5 `DecideAbstain`) |
| 5 | **Hallucinated citation sentences** | Brain can fabricate a sentence or misattribute a claim | Default stub = rule-based `(Author, Year)` over a real `paper_id`; brain only *polishes* phrasing, never sources the id; label brain text **"draft — verify"** (D6 `CiteGenerator`) |
| 6 | **Query privacy (unpublished text)** | LOCAL context = unpublished manuscript prose; external brain leaks pre-publication work | **Brain opt-in, OFF by default**; retrieval/rerank fully local (no network on core path); per-request consent + privacy banner; auto-disable without key; no raw-context logging when brain off (`agent/llm_orchestrator.py`, `api/ui.py`) |
| 7 | **Citation cartels / coordinated gaming** | Wording tuned to repeatedly surface a clique; signals reverse-engineerable | Treat outputs as suggestions; rate-limit; log query patterns; don't expose raw internal scores; diversity constraints (`api/main.py`, presentation layer) |
| 8 | **Dual-use / academic integrity** | "Citation laundering" — citing without reading | Position as discovery/recall aid; require human verification; surface snippet + abstract before citing; document intended use (§1, §5; UI copy) |
| 9 | **Domain / language bias** | arXiv skews STEM/English; SPECTER2/SciNCL CS-heavy → weak for humanities / non-English | State scope limits; report **per-category Recall**; don't deploy cross-discipline without re-eval (`training/evaluate.py`, scope banner) |
| 10 | **License hygiene of training edges** | Mining contexts from full text may pull non-permissive sources | Core path permissive (corpus **CC0**; bge/scincl **MIT**, specter2 **Apache**, reranker **Apache**); flag CC-BY-NC (`copenlu/citeworth`) / unlicensed (`scibert`, `sentence-transformers/specter`) / ODC-BY (`scirepeval`) as research-only; keep out of shippable model (`config.py`, `data/download_dataset.py`) |

---

## 7. Monitoring, accountability, and review triggers

Responsible operation is continuous, not a one-time sign-off. The following are tracked (`monitoring/drift_report.py`, `grading/checklist.py`) and trigger human review:

- **Self-recommendation rate** rising → tighten D2 filters / investigate gaming.
- **Head-vs-tail Recall gap** widening or **citation-count skew** of recommendations climbing → re-tune popularity-debiasing.
- **Abstain rate** collapsing toward zero → suspect mis-calibrated thresholds (false confidence) rather than success.
- **Per-category Recall** dropping for a discipline → block deployment to that discipline until re-evaluated.
- **Index drift** — any blue/green re-embed re-validates Recall@K on held-out edges before the atomic flip; `/healthz` refuses to serve on embedding-dim ≠ index-dim mismatch.

**Accountability.** Recommendations are advisory; the human author/reviewer remains responsible for every citation they insert. The system records a per-request `trace` and `index_version` so any suggestion can be reproduced and audited after the fact.

---

## 8. Summary

`citerec` is built so that its benefits — faster, more inclusive literature discovery for authors and reviewers — are realized without its citation-specific harms. The dominant fairness risk, **popularity entrenchment**, is met with head-vs-tail evaluation and optional popularity-debiasing; **self-citation and cartel gaming** with default self-exclusion and anti-gaming hygiene; **domain/language bias** with explicit scope limits and per-category reporting; **privacy** with a local-only core path and an opt-in, off-by-default brain; and **academic-integrity misuse** with a suggest-don't-insert design, snippet-before-cite verification, and an honest abstain gate. Every recommendation is explainable to a non-technical user through a `reason`, a snippet, transparent scores, a decision trace, and the option to abstain — and the entire shippable path stays license-clean, with all research-only datasets and unlicensed bases quarantined out of any redistributable model.
