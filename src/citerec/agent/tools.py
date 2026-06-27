"""Agent tools — each operates on the JobState and returns it.

Tools run against the CiteEngine primitives (dense+BM25+RRF prefetch, cross-encoder
rerank, self-citation/duplicate filtering). They work with the TF-IDF fallback
retriever + identity reranker over the seed corpus, so the whole prefetch→rerank
pipeline runs offline for tests/CI. The orchestrator wraps each call with
timing/trace; tools never raise past the orchestrator.
"""

from __future__ import annotations

from typing import List

from ..config import AppConfig
from ..logging_utils import get_logger
from ..search.expand import build_query_text, expand_query, parse_context
from . import policy
from .state import Decision, JobState

logger = get_logger(__name__)


def _intent_for_mode(mode: str) -> str:
    # GLOBAL (paper→papers) leans conceptual; LOCAL (sentence→paper) is hybrid.
    return "conceptual" if mode == "global" else "hybrid"


def tool_understand(job: JobState, cfg: AppConfig, *, brain=None) -> JobState:
    """S0 PARSE_CONTEXT + S1 DETECT_MODE (D1)."""
    parsed = parse_context({"context": job.context, "citing_title": job.citing_title,
                            "citing_abstract": job.citing_abstract},
                           local_chars=cfg.data.local_context_chars,
                           marker_token=cfg.data.cite_marker_token)
    route = policy.detect_mode(parsed, job.requested_mode, cfg.agent)
    mode = route["mode"]
    llm_used = False
    if brain is not None and brain.available() and job.requested_mode == "auto":
        hint = brain.route_mode(parsed)
        if hint in ("local", "global"):
            mode, llm_used = hint, True
    job._parsed = parsed
    job.mode = mode
    job.query_text = build_query_text(parsed, mode)
    job.expanded_query = job.query_text
    job.add_decision(Decision("D1", "mode_routing", mode,
                              detail=route["reason"], llm_used=llm_used))
    return job


def _prefetch_once(job: JobState, engine, cfg: AppConfig, query: str, k: int):
    return engine.prefetch(query, k, intent=_intent_for_mode(job.mode))


def tool_prefetch(job: JobState, cfg: AppConfig, *, engine) -> JobState:
    """S2 PREFETCH (dense∥BM25→RRF) + S3 FILTER_KNOWN (D2) + S4 COVERAGE_GATE (D3 widen)."""
    k = cfg.search.prefetch_k
    candidates, top_raw = _prefetch_once(job, engine, cfg, job.expanded_query, k)
    # D2 — self-citation / already-cited / duplicate filter
    kept, stats = engine.filter_candidates(
        candidates, exclude_ids=job.exclude_ids, citing_title=job.citing_title,
        show_already_cited=(cfg.agent.show_already_cited and job.mode == "global"))
    job.add_decision(Decision("D2", "self_cite_filter",
                              "filtered" if any(stats.values()) else "clean",
                              detail=f"self={stats['dropped_self']}, cited={stats['dropped_cited']}, "
                                     f"dup={stats['dropped_dup']}"))
    # D3 — coverage gate: widen when the pool is thin / low-confidence
    attempts = 0
    gate = policy.coverage_gate(len(kept), top_raw, attempts, cfg.agent)
    while gate["needs_widen"]:
        top_texts = [engine.texts.get(cid, "") for cid, _ in kept[:3]]
        job.expanded_query = expand_query(job.query_text, top_texts)
        k = min(k * cfg.agent.widen_factor, max(cfg.search.prefetch_k, len(engine.papers)))
        candidates, top_raw = _prefetch_once(job, engine, cfg, job.expanded_query, k)
        kept, stats = engine.filter_candidates(
            candidates, exclude_ids=job.exclude_ids, citing_title=job.citing_title,
            show_already_cited=(cfg.agent.show_already_cited and job.mode == "global"))
        attempts += 1
        gate = policy.coverage_gate(len(kept), top_raw, attempts, cfg.agent)
    job._candidates = kept
    job.n_candidates = len(kept)
    job.add_decision(Decision("D3", "coverage_gate", "widened" if attempts else gate["branch"],
                              score=gate["top_score"], detail=f"n={len(kept)}, widen_attempts={attempts}"))
    return job


def tool_rerank(job: JobState, cfg: AppConfig, *, engine) -> JobState:
    """S5 RERANK_GATE (D4) — gated cross-encoder over the top-Kr prefetched candidates."""
    cands = job._candidates
    gate = policy.rerank_gate(cands, cfg.agent)
    if gate["rerank"] and cfg.reranker.enabled:
        ids = [cid for cid, _ in cands[: cfg.reranker.top_k_rerank]]
        reranked = engine.rerank(job.query_text, ids)
        rest = [(cid, s) for cid, s in cands if cid not in {i for i, _ in reranked}]
        job._candidates = reranked + rest
        job._reranked = True
        job.model_versions["reranker"] = getattr(engine.reranker, "name", "?")
    job.add_decision(Decision("D4", "rerank_gate", gate["branch"], score=gate["margin"],
                              detail=f"reranked={job._reranked}"))
    return job


def _overlap_reason(query: str, paper_text: str) -> str:
    import re
    qs = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 4}
    ps = {w for w in re.findall(r"[a-z0-9]+", paper_text.lower()) if len(w) > 4}
    shared = list(qs & ps)[:4]
    return ("shares: " + ", ".join(shared)) if shared else "semantic match to context"


def tool_present(job: JobState, cfg: AppConfig, *, engine, brain=None) -> JobState:
    """S6 DECIDE_ABSTAIN (D5) + S7 PRESENT (+ optional D6 citation-sentence draft)."""
    top = job._candidates[: cfg.search.final_k]
    best = top[0][1] if top else None
    gate = policy.abstain_gate(best, job.mode, job._reranked, cfg.agent)
    job.add_decision(Decision("D5", "abstain_gate", gate["branch"], score=gate["best"],
                              detail=f"threshold={gate['threshold']}, reranked={job._reranked}"))
    recs = []
    if not gate["abstain"]:
        for rank, (cid, score) in enumerate(top):
            p = engine.get(cid)
            if not p:
                continue
            recs.append({
                "paper_id": cid, "rank": rank + 1, "score": round(float(score), 4),
                "reranked": job._reranked, "title": p.title, "authors": p.authors,
                "year": p.year, "categories": p.categories,
                "abstract": p.abstract[: cfg.search.max_abstract_chars],
                "reason": _overlap_reason(job.query_text, p.text)})
    job.recommendations = recs
    # D6 (optional) — draft a citing sentence over the chosen papers
    if cfg.agent.generate_citation_sentence and recs and job.mode == "local":
        sentence = None
        if brain is not None and brain.available():
            sentence = brain.draft_citation_sentence(job.context, recs)
        if not sentence:
            top1 = recs[0]
            cite = f"({top1.get('authors','?')}, {top1.get('year','n.d.')})"
            sentence = (job.context or "").replace(cfg.data.cite_marker_token, cite)
        job.metrics["citation_sentence"] = sentence
        job.add_decision(Decision("D6", "citation_generation", "drafted",
                                  llm_used=bool(brain and brain.available())))
    job.model_versions["retriever"] = getattr(engine.dense, "name", "?") + ":" + getattr(engine.dense, "version", "?")
    return job


__all__ = ["tool_understand", "tool_prefetch", "tool_rerank", "tool_present"]
