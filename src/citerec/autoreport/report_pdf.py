"""Generate the submission report.pdf for the Citation Recommendation system.

A 10–15 page report covering every Section-I deliverable: problem & business
value, data, model + baselines, the held-out IR results table (Recall@k / MRR /
MAP / nDCG: fine-tuned retriever vs BM25 vs zero-shot), the agent architecture
(decisions D1–D5), deployment, continual learning & monitoring, data privacy &
robustness, project plan, and ethics. Live numbers come from ``run_dir()``
artifacts via :mod:`artifact_loader`; missing metrics degrade to placeholders.

Section prose is **self-contained** (built into this module, adapted from the
design brief) so the report renders even with no ``docs/*.md`` present; if a
``docs/<file>.md`` exists it is used instead. reportlab is lazy-imported; when it
is unavailable a Markdown fallback (``report.md``) is written and returned.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger, utc_now_iso
from . import charts as charts_mod
from .artifact_loader import (base_model, eval_metric, global_metric, has_eval,
                              latency, load_artifacts, model_version, read_doc)

logger = get_logger(__name__)

_SUBTITLE = ("Context→cited-paper citation recommendation: a trainable bi-encoder "
             "prefetcher fused with BM25 (RRF), a gated cross-encoder reranker, and "
             "an agentic LOCAL/GLOBAL decision pipeline (SciLit-style Prefetch+Rerank).")

# (heading, docs/*.md filename to prefer if present)
_SECTIONS = [
    ("1. Problem Definition & Business Value", "problem_definition.md"),
    ("2. Data Description", "data_description.md"),
    ("3. Model Selection & Optimization", "model_selection.md"),
    ("4. Evaluation Protocol & Baselines", "evaluation.md"),
    ("5. Agent Architecture (Decisions D1–D5)", "agent_architecture.md"),
    ("6. Deployment", "deployment.md"),
    ("7. Continual Learning & Monitoring", "continual_learning_monitoring.md"),
    ("8. Data Privacy & Model Robustness", "privacy_robustness.md"),
    ("9. Project Plan & Teamwork", "project_plan.md"),
    ("10. Ethics & Responsible AI", "ethics_statement.md"),
]


# ─────────────────────────────────────────────────────────────────────────────
# Built-in section prose (Markdown). Used when docs/<file>.md is absent.
# ─────────────────────────────────────────────────────────────────────────────

def _builtin_sections(cfg: AppConfig, arts: Dict[str, Any]) -> Dict[str, str]:
    r10 = eval_metric(arts, "model", "recall@10")
    b10 = eval_metric(arts, "bm25", "recall@10")
    mrr = eval_metric(arts, "model", "mrr@10")
    res_line = (f"In the latest held-out eval the fine-tuned retriever reaches "
                f"Recall@10 **{r10:.3f}** vs BM25 **{b10:.3f}** (MRR@10 **{mrr:.3f}**)."
                if (r10 is not None and b10 is not None and mrr is not None)
                else "Run `citerec evaluate` to populate the live numbers here.")
    return {
        "problem_definition.md": f"""
## What it does
Given (a) a **citation context** — a sentence/passage in a manuscript where a
citation marker belongs, optionally plus the citing paper's title/abstract — or
(b) a **whole query paper**, recommend papers to **cite** from a large corpus.

## Two modes, one trained encoder
- **LOCAL** — anchor is a single citation-context window (text around the marker
  with the cited-paper info masked) plus optional title/abstract → the specific
  cited paper (usually single ground-truth).
- **GLOBAL** — anchor is the whole query paper (title + abstract) → the set of
  papers it should cite (multi-relevant). `/related` is the GLOBAL "more like this".

## Users & jobs-to-be-done
- **Author drafting a manuscript** — "I wrote a claim; suggest the citation that
  belongs here" (writing assistant, LOCAL).
- **Researcher doing related work** — "Given my abstract, what am I missing?" (GLOBAL).
- **Reviewer / editor** — "Is this reference list complete?" (completeness, GLOBAL).
- **Discovery tool** — "More papers like this one" (`/related`).

## Success metrics
- **Business:** suggestion acceptance rate (top-1/top-5 keep-rate), time-to-find
  a citation vs manual search, recall coverage of a paper's true references, and
  abstention quality (fraction of "no confident citation" answers that were right).
- **Technical:** **Recall@K (= Hits@K)** is the headline (SciLit/Gu et al.); MRR is
  the second headline; MAP@K for GLOBAL multi-relevant ordering; nDCG@K for graded
  position-aware quality; p50/p95 latency.

## Contribution to demonstrate
Fine-tuning the bi-encoder on **real citation edges** (context → cited paper)
beats zero-shot SPECTER2/SciNCL/bge, and adding the cross-encoder reranker lifts
it further — SciLit's central claim. {res_line}
""",
        "data_description.md": """
## Candidate corpus (the pool we recommend *from*)
- **`gfissore/arxiv-abstracts-2021`** (CC0-1.0, ~2.0M papers): title, abstract,
  categories, authors, versions. **No citation edges** — pure metadata, so it is
  only the candidate pool / offline base, never the supervision label.

## Citation supervision (the gold edges we *train* on)
- **GLOBAL — `allenai/scirepeval :: cite_prediction`** (ODC-BY, 676K train
  triplets `{query, pos, neg}`; `cite_prediction_new` = 6.2M for scale): drop
  straight into MultipleNegativesRankingLoss as (anchor, positive, hard-negative).
- **LOCAL — `saier/unarXive_citrec`** (CC-BY-SA-4.0): real (context paragraph →
  cited paper) pairs; the OpenAlex label id is hydrated to title+abstract. The
  only verified permissive HF source of true (context → cited) pairs.
- **Synthetic local pairs (clearly labelled, warm-up only)** for arXiv-anchored
  contexts: mask the marker, take the citing abstract's most-similar sentence as
  the local context, pseudo-positive = a real cited neighbour.

## Held-out evaluation
- **GLOBAL — `BeIR/scidocs` (+ `BeIR/scidocs-qrels`)** (CC-BY-SA-4.0; corpus 25.7K,
  queries 1.0K, qrels = cite relevance) and `mteb/scidocs-reranking`.
- **LOCAL — `saier/unarXive_citrec` test split**; canonical ACL-200/RefSeer/arXiv
  benchmarks (research-use, GitHub) as cross-checks.

## Splitting & hygiene
Split by **citing-paper**, not by edge — no paper in val appears in any train
pair. The candidate pool excludes the citing paper and its versions. Out-of-snapshot
targets are dropped from gold (counted as coverage loss). For offline tests a small
**seed corpus (~46 papers + hand-set citation links + local contexts)** stands in,
with `use_hf_corpus=False` / `use_hf_cite=False`.
""",
        "model_selection.md": f"""
## Trainable core
A **context→cited-paper bi-encoder** (the SciLit/HAtten prefetcher), optionally
followed by a **(context, candidate) cross-encoder reranker**. Unlike synthetic
title→abstract pairs, the **citation edge itself is the gold label** — the positive
is the paper actually cited. One encoder serves both modes (LOCAL = sentence
anchor, GLOBAL = paper anchor; same edges, different pooling).

- **Base encoder:** `{base_model(arts)}` (default `BAAI/bge-small-en-v1.5`, MIT,
  384-d — smallest FAISS index, T4-friendly). Domain upgrades: `malteos/scincl`
  (768-d, MIT, citation-graph prior) and `allenai/specter2_base` (Apache).
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache, 22.7M); stronger
  alt `BAAI/bge-reranker-base` on larger GPUs.

## Optimization
- **Loss:** MultipleNegativesRankingLoss (scale 20) — batch size *is* the
  in-batch-negative count; `BatchSamplers.NO_DUPLICATES` is mandatory.
- **Hard negatives:** the pre-mined `neg` column + BM25 top-K minus gold, then an
  iterative *train → re-embed → re-prefetch* loop with a false-negative scrub
  (exclude the anchor's other true citations — co-citations are the trap).
- **Schedule:** 1–2 epochs (bi-encoder), 1 (reranker); select on an IR metric
  (nDCG@10 / Recall@K / MRR), never `eval_loss`; `load_best_model_at_end`.
- **Precision auto-adapt:** bf16+tf32 on Ampere+ (H100/A100/L4), fp16 on T4;
  CachedMNRL `mini_batch_size=16` when VRAM < 24 GB.

The reranker is trained **after** the prefetcher so its hard negatives (from the
prefetcher's top-K) are realistic — exactly SciLit's two-stage recipe.
""",
        "evaluation.md": f"""
## Protocol (held-out citation edges)
Build the paper graph; for citing paper P with reference set R(P):
- **LOCAL** — per in-text marker, query = masked citation context (+ optional
  title/abstract); relevant = the specific cited paper (usually single-gold, so
  Recall@K = Hits@K).
- **GLOBAL** — query = citing paper (title+abstract); relevant = all of R(P) in
  corpus (multi-relevant). Held-out via `BeIR/scidocs` + qrels.

Split by time or paper (no test edge in training pairs); the candidate pool is the
full corpus minus the citing paper and its versions.

## Metrics
- **Recall@K (= Hits@K)**, K ∈ {{5,10,20,50,100,…}} — headline. Report prefetch-stage
  Recall@large-K and end-to-end (post-rerank) Recall@small-K separately.
- **MRR** — second headline (rank of the first/only cited paper).
- **MAP@K** — GLOBAL multi-relevant ordering. **nDCG@K** — graded/position-aware.
- **Latency** — p50/p95 of `total_ms` (prefetch single-digit ms; gated rerank
  dominates at ~70 ms / 200 pairs on GPU).

## Baselines
1. **BM25** prefetch (lexical, no training).
2. **Zero-shot dense** — un-fine-tuned bge-small / SPECTER2 / SciNCL.
3. **RRF fusion** of BM25 + zero-shot dense.
4. **Ablation — prefetch-only vs prefetch+rerank** (our fine-tuned bi-encoder ±
   the cross-encoder) — the central SciLit claim.

{res_line} Reference targets from HAtten/SciLit (sanity only, different corpus):
ACL-200 MRR 0.531 / R@10 0.779; arXiv 0.278 → 0.475 (prefetch → rerank).
""",
        "agent_architecture.md": """
## FSM
A deterministic finite-state machine; every tool returns a uniform
`{ok, data, meta, error}` dict and every transition is logged to a trace. States:
`PARSE_CONTEXT → DETECT_MODE → PREFETCH (dense ∥ BM25 → RRF) → FILTER_KNOWN →
COVERAGE_GATE (loop ≤ 2) → RERANK_GATE → DECIDE_ABSTAIN → PRESENT`. An optional
LLM **brain** (`claude-opus-4-8`, OFF by default) may only *propose a value from a
closed legal set*; rules clamp to bounds and win on disagreement.

## Five decisions (each acts on the model's own intermediate output)
- **D1 — mode routing.** `local_context` present and short (≤ 60 words / ~200 chars)
  → **LOCAL** (query = masked context + title + abstract); only title/abstract →
  **GLOBAL**. Brain may propose LOCAL/GLOBAL/MIXED; rule forces L/G if a signal is missing.
- **D2 — self-cite / already-cited filter.** Drop self-cites (id match, or title
  cosine ≥ 0.95 + author overlap, or same arXiv base version) always; drop
  already-cited unless GLOBAL with `show_existing`; dedup by (title, authors).
- **D3 — coverage gate.** Fire when `rrf_top1 < 0.40` OR `pool < 30` OR
  `overlap_frac < 0.15`: **widen** N (200→500→1000), add ≤3 expansion keywords,
  re-fuse; loop ≤ 2.
- **D4 — rerank gate.** `margin = score[1] − score[2]`; ambiguous (`margin < 0.05`
  OR `pool > 100`) → run the cross-encoder on top Kr (LOCAL 100, GLOBAL 50); else
  keep the RRF order (skip the expensive CE).
- **D5 — abstain gate.** `best = max final score`; abstain when `best < τ_abstain`
  (LOCAL 0.35, GLOBAL 0.25) — return the nearest top-3 with a reason instead of a
  forced list. The brain can only abstain *more* conservatively, never below the
  hard floor 0.15.
- *(D6, optional, off by default)* — citation-sentence generation when confident
  and `mode ∈ {LOCAL, MIXED}`; the id always comes from a real `paper_id`, never the brain.

The agent emits `{mode, recommendations[], decisions[], trace[], metrics}` with a
full audit trail; it runs fully on rules with **zero paid API calls** by default.
""",
        "deployment.md": """
## Serving
A single FastAPI process reuses the P08 serving stack. The hot path is FAISS
prefetch (always on); BM25 and the cross-encoder are gated; the brain is opt-in
and OFF by default. Heavy deps are lazy-imported so the package imports and runs
on numpy/pandas/sklearn alone (TF-IDF dense + sklearn cosine rerank fallbacks).

## Endpoints
- `POST /recommend` — `{context, citing_title?, citing_abstract?, mode, top_k,
  options}` → ranked `candidates[]` with `score`, `prefetch_score`, `reranked`,
  `reason`, snippet, plus `mode`, `decisions{}`, `timings_ms{}`, `index_version`,
  `model_version{}` and an optional `citation_sentence_stub`.
- `GET /related/{paper_id}` — GLOBAL neighbours of an existing corpus paper.
- `GET /healthz` — readiness incl. **embedding-dim == index-dim** guard (refuses
  to serve on mismatch). `GET /version` — pinned versions, git SHA, snapshot date.

## UI / CLI / packaging
Gradio UI with LOCAL (manuscript paragraph + `[CITATION]` marker) and GLOBAL
(title+abstract) inputs, a "Why this paper?" expander showing `decisions{}` and
`timings_ms`, and a privacy banner when the brain is enabled. CLI `citerec
recommend / related / index / serve`. Multi-stage Docker (CPU `faiss-cpu` default)
and an HF Space (Docker SDK) that bakes a small demo index and auto-disables the
brain when `ANTHROPIC_API_KEY` is unset.

## Latency, scalability, versioning
FAISS IVF/HNSW for ~2M vectors (PQ keeps RAM modest); cap `prefetch_k`, batch
rerank pairs, allow a `rerank:false` fast tier. Index sharding by category/year
for horizontal scale. **Blue/green re-embed:** build a new index under a new
`index_version`, validate Recall@K on held-out eval, atomic flip — scores are only
comparable within one `index_version`.
""",
        "continual_learning_monitoring.md": """
## Continual learning
- **Corpus refresh:** new arXiv snapshots are re-embedded under a new
  `index_version`; the blue/green flip happens only after Recall@K on held-out
  eval is non-regressing.
- **Edge refresh:** newly published citation edges feed an iterative
  *train → re-embed → re-prefetch* loop; hard negatives are re-mined each round
  with the false-negative scrub so co-citations are not mistaken for negatives.
- **Threshold tuning:** the agent's D3/D4/D5 thresholds are re-tuned on a held-out
  slice (`citerec tune`) and pinned per release.

## Monitoring
- **Quality drift:** track Recall@10 / MRR / abstain-rate on a rolling eval slice;
  alert on regression beyond a tolerance band.
- **Operational:** p50/p95 of prefetch / rerank / total latency, rerank-gate fire
  rate, widen-loop frequency, and the share of requests that abstain.
- **Distribution drift:** query length / category mix vs the training distribution
  and the self-recommendation rate (a gaming signal). Query logs are sampled, not
  retained in raw form when the brain is off.
""",
        "privacy_robustness.md": """
## Data privacy
- **Query privacy (unpublished text).** A LOCAL context is unpublished manuscript
  prose. The retrieval/rerank core path is fully **local — no network** — and the
  optional brain is **opt-in, OFF by default**, auto-disabled without an API key,
  with a per-request privacy banner. No raw-context logging when the brain is off.
- **License hygiene.** The shippable path stays permissive: corpus CC0, encoders
  MIT/Apache, reranker Apache. CC-BY-NC (citeworth) and unlicensed (scibert,
  sentence-transformers/specter) sources are flagged research-only and kept out of
  any redistributable model.

## Model robustness
- **Self-citation gaming** — `exclude_self` on by default; cap same-author fraction;
  log the self-recommendation rate.
- **Popularity / Matthew-effect bias** — report head-vs-tail Recall separately;
  offer log-citation-count debiasing so niche/new work is not buried.
- **Missing-citation false confidence** — score-threshold **abstain** instead of a
  forced top-k; always return a verifiable `paper_id` + snippet; suggest, never auto-insert.
- **Coverage & recency** — the corpus ends 2021 and is arXiv-only; the UI shows
  `index_version` + snapshot date and never claims exhaustiveness.
- **Graceful degradation** — every heavy dep has a numpy/sklearn fallback, so the
  service answers (in degraded mode) even when GPU libraries or the network are absent.
""",
        "project_plan.md": """
## Build order
1. Port the P08 retrieval/index/fusion/rerank infra + the offline seed-corpus path.
2. Wire datasets — `data/citation_pairs.py` (real edges + LOCAL contexts) and the
   dataset loaders (scirepeval, BeIR/scidocs, unarXive).
3. Fine-tune the bi-encoder (GPU-adaptive MNRL) on real citation edges.
4. Build FAISS + BM25 indices over the arXiv corpus.
5. Implement the `CitationAgent` FSM, tools, and decisions D1–D5.
6. (Optional) train the cross-encoder reranker on prefetcher top-K triplets.
7. Ship `/recommend` + `/related` API, Gradio UI, CLI, Docker / HF Space.
8. Run the evaluation protocol and fill the results tables.
9. Reports, monitoring, grading checklist, end-to-end autopilot.

## Teamwork & reproducibility
Single-author project (Le Dinh Minh Quan, 23127460). ~70% of the code ports from
the P08 "scisearch" stack verbatim; the new surface is four focused additions —
`citation_pairs.py`, `train_reranker.py` + retargeted `train_retriever`, the
prefetch→rerank agent, and the MAP metric. All paths come from config/env (nothing
hard-coded); every run writes versioned JSON under `run_dir()`; tests run offline
with the seed corpus.
""",
        "ethics_statement.md": """
## Intended use & dual-use
The system is positioned as a **discovery / recall aid** — it suggests citations,
it never auto-inserts them, and it surfaces the snippet + abstract so a human can
verify before citing. This guards against "citation laundering" (citing without
reading) and academic-integrity misuse.

## Key risks & mitigations
- **Popularity / Matthew-effect bias** → long-tail coverage reporting + optional
  popularity debiasing.
- **Self-citation & citation-cartel gaming** → `exclude_self` by default, same-author
  caps, rate limiting, no exposed raw scores, diversity constraints.
- **False confidence on missing citations** → score-threshold abstain with a
  verifiable `paper_id`.
- **Hallucinated citation sentences** → the default stub is a rule-based
  `(Author, Year)` over a real id; the brain only polishes phrasing and is labelled
  "draft — verify".
- **Query privacy** → local-only core path; brain opt-in, OFF by default.
- **Domain / language bias** → arXiv skews STEM/English; scope limits are stated and
  per-category Recall is reported before any cross-discipline deployment.

The default configuration is license-clean and offline-capable end to end.
""",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Markdown → reportlab flowables (ported from P08)
# ─────────────────────────────────────────────────────────────────────────────

def _esc(s: str) -> str:
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", s)
    s = s.replace("&", "&amp;").replace("<b>", "\x00b\x00").replace("</b>", "\x00/b\x00")
    s = s.replace("<font face='Courier'>", "\x00f\x00").replace("</font>", "\x00/f\x00")
    s = s.replace("<", "&lt;").replace(">", "&gt;")
    s = (s.replace("\x00b\x00", "<b>").replace("\x00/b\x00", "</b>")
          .replace("\x00f\x00", "<font face='Courier'>").replace("\x00/f\x00", "</font>"))
    return s


def _md_to_flowables(md: str, styles, max_lines: int = 260):
    from reportlab.platypus import Paragraph, Preformatted, Spacer
    flow, lines, in_code, code, bullet = [], md.splitlines()[:max_lines], False, [], []

    def flush():
        nonlocal bullet
        for b in bullet:
            flow.append(Paragraph("• " + _esc(b), styles["Body"]))
        bullet = []

    for ln in lines:
        if ln.strip().startswith("```"):
            if in_code:
                flow.append(Preformatted("\n".join(code), styles["Code"])); code = []
            in_code = not in_code
            continue
        if in_code:
            code.append(ln); continue
        s = ln.rstrip()
        if not s:
            flush(); flow.append(Spacer(1, 5)); continue
        if s.startswith("#"):
            flush()
            level = len(s) - len(s.lstrip("#"))
            flow.append(Paragraph(_esc(s.lstrip("#").strip()), styles["H2" if level <= 2 else "H3"]))
        elif s.lstrip().startswith(("- ", "* ")):
            bullet.append(s.lstrip()[2:])
        elif s.lstrip().startswith("|") and "|" in s[1:]:
            flush()
            if not re.match(r"^\s*\|[\s:|-]+\|\s*$", s):
                cells = [c.strip() for c in s.strip().strip("|").split("|")]
                flow.append(Paragraph(_esc(" — ".join(cells)), styles["Body"]))
        else:
            flush(); flow.append(Paragraph(_esc(s), styles["Body"]))
    flush()
    return flow


def _results_table(arts: Dict[str, Any], styles):
    from reportlab.lib import colors
    from reportlab.platypus import Paragraph, Spacer, Table, TableStyle
    flow = [Paragraph("Results — citation retrieval quality (held-out IR eval)", styles["H3"])]
    rows = [["Metric", "BM25", "Zero-shot", "Retriever (ft)"]]
    if has_eval(arts):
        for key, label in [("recall@10", "Recall@10 ↑"), ("recall@5", "Recall@5 ↑"),
                           ("mrr@10", "MRR@10 ↑"), ("map@10", "MAP@10 ↑"),
                           ("ndcg@10", "nDCG@10 ↑")]:
            bv = eval_metric(arts, "bm25", key)
            zv = eval_metric(arts, "zero_shot_base", key)
            mv = eval_metric(arts, "model", key)
            rows.append([label,
                         f"{bv:.3f}" if bv is not None else "—",
                         f"{zv:.3f}" if zv is not None else "—",
                         f"{mv:.3f}" if mv is not None else "—"])
    else:
        rows.append(["—", "run `evaluate`", "—", "—"])
    t = Table(rows, hAlign="LEFT", colWidths=[120, 95, 95, 110])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b6cb0")),
                           ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 9),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")])]))
    flow += [t, Spacer(1, 6)]

    # optional GLOBAL multi-relevant block
    if (arts.get("eval") or {}).get("global"):
        flow.append(Paragraph("GLOBAL mode (multi-relevant) — model vs BM25", styles["H3"]))
        grows = [["Metric", "BM25", "Retriever"]]
        for key, label in [("recall@10", "Recall@10 ↑"), ("map@10", "MAP@10 ↑"),
                           ("ndcg@10", "nDCG@10 ↑"), ("mrr@10", "MRR@10 ↑")]:
            bv, mv = global_metric(arts, "bm25", key), global_metric(arts, "model", key)
            grows.append([label, f"{bv:.3f}" if bv is not None else "—",
                          f"{mv:.3f}" if mv is not None else "—"])
        gt = Table(grows, hAlign="LEFT", colWidths=[140, 110, 120])
        gt.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2f855a")),
                                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 9),
                                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eaf5ee")])]))
        flow += [gt, Spacer(1, 6)]

    lat = latency(arts, "total", "p50")
    if lat is not None:
        flow.append(Paragraph(f"Latency: total p50 ≈ {lat:.0f} ms "
                              f"(rerank p95 ≈ {latency(arts, 'rerank', 'p95') or 0:.0f} ms).",
                              styles["Body"]))
    flow.append(Spacer(1, 8))
    return flow


def generate_report(cfg: AppConfig, title: Optional[str] = None, author: Optional[str] = None,
                    out_path: Optional[str] = None) -> str:
    title = title or cfg.project_title
    author = author or cfg.author
    arts = load_artifacts(cfg)
    out = Path(out_path) if out_path else run_dir() / "report" / "report.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    builtins = _builtin_sections(cfg, arts)

    def section_md(fname: str) -> str:
        doc = read_doc(fname)
        return doc if doc.strip() else builtins.get(fname, "")

    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.platypus import (Image, PageBreak, Paragraph,
                                        SimpleDocTemplate, Spacer)
    except Exception as exc:
        logger.warning("reportlab unavailable (%s); writing markdown report", exc)
        md = f"# {title}\n\n{author} (Student {cfg.student_id})\n\n{_SUBTITLE}\n\n"
        md += f"_Generated {utc_now_iso()} · model {model_version(arts)}_\n"
        for hd, fn in _SECTIONS:
            md += f"\n\n# {hd}\n" + section_md(fn)
        alt = out.with_suffix(".md")
        alt.write_text(md, encoding="utf-8")
        logger.info("Report (markdown fallback) -> %s", alt)
        return str(alt)

    base = getSampleStyleSheet()
    styles = {
        "Title": ParagraphStyle("T", parent=base["Title"], fontSize=22, leading=26),
        "H2": ParagraphStyle("H2", parent=base["Heading2"], textColor="#1a365d", spaceBefore=10),
        "H3": ParagraphStyle("H3", parent=base["Heading3"], textColor="#2b6cb0"),
        "Body": ParagraphStyle("B", parent=base["BodyText"], fontSize=9.5, leading=13),
        "Code": ParagraphStyle("C", parent=base["Code"], fontSize=7.5, leading=9, backColor="#f4f6f8"),
        "Meta": ParagraphStyle("M", parent=base["BodyText"], fontSize=11, leading=15),
    }
    try:
        built = dict(charts_mod.build_all(arts, out.parent / "charts"))
    except Exception as exc:
        logger.info("charts skipped (%s)", exc)
        built = {}

    story: List[Any] = [
        Spacer(1, 5 * cm), Paragraph(title, styles["Title"]), Spacer(1, 1 * cm),
        Paragraph(f"<b>{author}</b> — Student {cfg.student_id}", styles["Meta"]),
        Paragraph("NLP in Industry — Final Assignment (P09)", styles["Meta"]),
        Paragraph(_SUBTITLE, styles["Meta"]),
        Paragraph(f"Generated {utc_now_iso()}", styles["Body"]),
        Paragraph(f"Trained retriever: <b>{model_version(arts)}</b> (base {base_model(arts)})", styles["Body"]),
    ]
    story.append(PageBreak())
    story += _results_table(arts, styles)
    for name in ("baseline", "recall", "wins"):
        if name in built:
            story += [Image(str(built[name]), width=13 * cm, height=7.3 * cm), Spacer(1, 6)]
    story.append(PageBreak())

    for heading, fname in _SECTIONS:
        story.append(Paragraph(heading, styles["H2"]))
        story += _md_to_flowables(section_md(fname), styles)
        story.append(PageBreak())

    try:
        SimpleDocTemplate(str(out), pagesize=A4, topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                          leftMargin=1.8 * cm, rightMargin=1.8 * cm, title=title, author=author).build(story)
    except Exception as exc:
        logger.warning("reportlab build failed (%s); writing markdown report", exc)
        md = f"# {title}\n\n{author} (Student {cfg.student_id})\n\n{_SUBTITLE}\n\n"
        for hd, fn in _SECTIONS:
            md += f"\n\n# {hd}\n" + section_md(fn)
        alt = out.with_suffix(".md")
        alt.write_text(md, encoding="utf-8")
        return str(alt)
    logger.info("Report -> %s", out)
    return str(out)


__all__ = ["generate_report"]
