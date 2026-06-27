"""Decision-point logic for the citation-recommendation agent (pure, testable).

Five explicit decision points act on the model's own intermediate outputs:
* **D1** mode routing — LOCAL (a citation-context sentence → the cited paper) vs
  GLOBAL (a query paper → its reference set), from the parsed query fields.
* **D2** self-citation / already-cited filter — drop the citing paper itself,
  papers already cited, and duplicates (decision recorded from the engine's stats).
* **D3** prefetch-coverage gate — widen the prefetch (more candidates / expand the
  query) when the candidate pool is thin or low-confidence.
* **D4** rerank gate — run the costly cross-encoder only when the head of the
  ranking is ambiguous (small score spread or a large pool).
* **D5** confidence / abstain gate — return "no confident citation found" instead
  of forcing a weak recommendation (avoids false-confidence citations).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from ..config import AgentConfig
from ..models.bm25 import tokenize


# ── D1 ───────────────────────────────────────────────────────────────────────
def detect_mode(parsed: Dict, requested_mode: str, cfg: AgentConfig) -> Dict:
    """LOCAL when a (short) citation context is present; GLOBAL when only paper meta."""
    if requested_mode in ("local", "global"):
        return {"mode": requested_mode, "branch": requested_mode, "reason": "requested"}
    ctx = parsed.get("local_context", "")
    n_words = parsed.get("context_words", len(ctx.split()))
    has_ctx = bool(ctx) and (parsed.get("marker_present") or n_words <= cfg.local_max_context_words)
    has_meta = bool(parsed.get("citing_title") or parsed.get("citing_abstract"))
    if has_ctx:
        return {"mode": "local", "branch": "local", "reason": f"context present ({n_words} words)"}
    if has_meta:
        return {"mode": "global", "branch": "global", "reason": "only title/abstract"}
    # only a long context and no meta → treat as global query
    return {"mode": "global" if n_words > cfg.local_max_context_words else "local",
            "branch": "fallback", "reason": "no clear signal"}


# ── D3 ───────────────────────────────────────────────────────────────────────
def coverage_gate(n_candidates: int, top_raw_score: float, attempts: int, cfg: AgentConfig) -> Dict:
    """``top_raw_score`` = best raw dense cosine, NOT the RRF score."""
    needs = (n_candidates < cfg.min_candidates or top_raw_score < cfg.min_top_score) \
        and attempts < cfg.max_widen_attempts
    return {"needs_widen": needs, "branch": "widen" if needs else "ok",
            "n": n_candidates, "top_score": round(float(top_raw_score), 4)}


# ── D4 ───────────────────────────────────────────────────────────────────────
def rerank_gate(candidates: List[Tuple[str, float]], cfg: AgentConfig) -> Dict:
    if len(candidates) < 3:
        return {"rerank": False, "branch": "skip", "margin": None}
    if len(candidates) > cfg.rerank_big_pool:
        return {"rerank": True, "branch": "rerank", "margin": None}
    top, second = candidates[0][1], candidates[1][1]
    margin = abs(top - second) / (abs(top) or 1.0)
    rerank = margin <= cfg.rerank_margin           # head close/ambiguous => rerank
    return {"rerank": rerank, "branch": "rerank" if rerank else "skip", "margin": round(margin, 4)}


# ── D5 ───────────────────────────────────────────────────────────────────────
def abstain_gate(best_score: float, mode: str, reranked: bool, cfg: AgentConfig) -> Dict:
    """Decide whether there is a confident citation to recommend."""
    if best_score is None:
        return {"abstain": True, "branch": "abstain", "threshold": None, "best": None}
    tau = cfg.abstain_local if mode == "local" else cfg.abstain_global
    # cross-encoder scores are logits (unbounded); only gate raw-score (non-reranked) prefetch
    abstain = (not reranked) and (best_score < tau)
    return {"abstain": abstain, "branch": "abstain" if abstain else "recommend",
            "threshold": tau, "best": round(float(best_score), 4)}


__all__ = ["detect_mode", "coverage_gate", "rerank_gate", "abstain_gate"]
