"""Cross-encoder reranker — the fine (second) stage that re-scores the prefetched
candidate papers against the citation context, plus an identity fallback.

This is SciLit's reranking stage: a cross-encoder reads the (citation-context,
candidate-paper) pair jointly and produces a relevance score, fixing the ranking
the bi-encoder prefetch got approximately right. It loads a fine-tuned checkpoint
when present, else the base `cross-encoder/ms-marco-MiniLM-L-6-v2`, else degrades
to the dependency-free `IdentityReranker` (keeps prefetch order) so the pipeline
runs with no torch.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from ..config import RerankerConfig
from ..logging_utils import get_logger
from .model_registry import resolve_latest

logger = get_logger(__name__)


class CrossEncoderReranker:
    name = "cross-encoder"

    def __init__(self, model, top_k: int, version: str = "ce-1.0"):
        self.model = model
        self.top_k = top_k
        self.version = version

    @classmethod
    def load(cls, cfg: RerankerConfig, device: Optional[str] = None) -> "CrossEncoderReranker":
        from sentence_transformers import CrossEncoder  # lazy
        # prefer a fine-tuned reranker checkpoint, else the base model id
        target = cfg.model
        version = "ce-base"
        try:
            latest = resolve_latest(cfg.output_dir)
        except Exception:
            latest = None
        if latest is not None:
            target, version = str(latest), "ce-finetuned"
        return cls(CrossEncoder(target, device=device), cfg.top_k_rerank, version=version)

    def rerank(self, query: str, candidates: List[Tuple[str, str]]) -> List[Tuple[str, float]]:
        """candidates = [(id, text)] -> [(id, score)] sorted desc. ``query`` is the
        citation context (the manuscript sentence/passage needing a citation)."""
        cand = candidates[: self.top_k]
        if not cand:
            return []
        scores = self.model.predict([(query, text) for _, text in cand])
        ranked = sorted(zip([c[0] for c in cand], [float(s) for s in scores]), key=lambda x: -x[1])
        return ranked


class IdentityReranker:
    name = "identity"
    version = "identity-1.0"

    def __init__(self, top_k: int = 30):
        self.top_k = top_k

    def rerank(self, query: str, candidates: List[Tuple[str, str]]) -> List[Tuple[str, float]]:
        # keep the incoming prefetch order, assign descending pseudo-scores
        return [(cid, 1.0 - i / max(1, len(candidates))) for i, (cid, _) in enumerate(candidates[: self.top_k])]


def load_reranker(cfg: RerankerConfig, device: Optional[str] = None):
    if cfg.enabled:
        try:
            return CrossEncoderReranker.load(cfg, device=device)
        except Exception as exc:
            logger.info("Cross-encoder reranker unavailable (%s); using identity reranker.", exc)
    return IdentityReranker(cfg.top_k_rerank)


__all__ = ["CrossEncoderReranker", "IdentityReranker", "load_reranker"]
