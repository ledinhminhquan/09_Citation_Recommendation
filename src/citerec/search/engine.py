"""The citation-recommendation engine: holds the candidate corpus + the dense
bi-encoder + BM25 + the cross-encoder reranker, and exposes the primitives the
agent orchestrates — the SciLit **prefetch → rerank** pipeline plus the
self-citation / duplicate filtering that citation recommendation needs.

Runs fully offline (TF-IDF retriever + identity reranker over the seed corpus)
and upgrades automatically when a fine-tuned retriever + a real cross-encoder are
present. Heavy model loads are lazy and guarded.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from ..config import AppConfig
from ..logging_utils import get_logger
from ..data.corpus import Paper, load_corpus
from ..models.bm25 import BM25Retriever
from .hybrid import rrf_fuse

logger = get_logger(__name__)

_NORM = re.compile(r"[^a-z0-9]+")


def normalize_title(title: str) -> str:
    return _NORM.sub(" ", (title or "").lower()).strip()


class CiteEngine:
    def __init__(self, cfg: AppConfig, dense_retriever, reranker):
        self.cfg = cfg
        self.dense = dense_retriever
        self.reranker = reranker
        self.bm25 = BM25Retriever()
        self.papers: Dict[str, Paper] = {}
        self.texts: Dict[str, str] = {}
        self._title_index: Dict[str, str] = {}      # normalized title -> id (self-cite detection)

    @classmethod
    def from_config(cls, cfg: AppConfig, *, load_model: bool = True,
                    papers: Optional[List[Paper]] = None) -> "CiteEngine":
        from ..models.retriever import load_dense_retriever
        from ..models.reranker import load_reranker, IdentityReranker
        dense = load_dense_retriever(cfg.model, prefer="dense" if load_model else "tfidf")
        reranker = load_reranker(cfg.reranker) if load_model else IdentityReranker(cfg.reranker.top_k_rerank)
        eng = cls(cfg, dense, reranker)
        eng.build(papers if papers is not None else load_corpus(cfg))
        return eng

    def build(self, papers: List[Paper]) -> "CiteEngine":
        self.papers = {p.id: p for p in papers}
        self.texts = {p.id: p.text for p in papers}
        self._title_index = {normalize_title(p.title): p.id for p in papers if p.title}
        self.bm25.index(self.texts)
        try:
            self.dense.build_index(self.texts)
        except Exception as exc:
            logger.warning("dense index build failed (%s)", exc)
        logger.info("Cite engine built: %d papers (dense=%s, reranker=%s)",
                    len(papers), getattr(self.dense, "name", "?"), getattr(self.reranker, "name", "?"))
        return self

    # ---- prefetch primitives ------------------------------------------------
    def dense_search(self, query: str, k: int) -> List[Tuple[str, float]]:
        try:
            return self.dense.search(query, k)
        except Exception as exc:
            logger.info("dense_search failed (%s)", exc)
            return []

    def bm25_search(self, query: str, k: int) -> List[Tuple[str, float]]:
        return self.bm25.search(query, k)

    def prefetch(self, query: str, k: int, *, intent: str = "hybrid") -> Tuple[List[Tuple[str, float]], float]:
        """dense ∥ bm25 → RRF. Returns (fused candidates, raw top dense cosine)."""
        dense = self.dense_search(query, k) if self.cfg.search.use_dense else []
        bm25 = self.bm25_search(query, k) if self.cfg.search.use_bm25 else []
        top_raw = dense[0][1] if dense else (0.5 if bm25 else 0.0)
        if intent == "keyword":
            rankings = [bm25, bm25, dense]
        elif intent == "conceptual":
            rankings = [dense, dense, bm25]
        else:
            rankings = [dense, bm25]
        fused = rrf_fuse([r for r in rankings if r], self.cfg.search.rrf_k, top=k)
        return fused, float(top_raw)

    def rerank(self, query: str, ids: List[str]) -> List[Tuple[str, float]]:
        return self.reranker.rerank(query, [(i, self.texts.get(i, "")) for i in ids])

    def related(self, paper_id: str, k: int) -> List[str]:
        p = self.papers.get(paper_id)
        if not p:
            return []
        hits = self.dense_search(p.text, k + 1) or self.bm25_search(p.text, k + 1)
        return [i for i, _ in hits if i != paper_id][:k]

    # ---- citation-specific filtering ---------------------------------------
    def detect_self(self, citing_title: str) -> Optional[str]:
        """Return the corpus id that IS the citing paper (exact normalized-title match), if any."""
        if not citing_title:
            return None
        return self._title_index.get(normalize_title(citing_title))

    def filter_candidates(self, candidates: List[Tuple[str, float]], *, exclude_ids: List[str],
                          citing_title: str = "", show_already_cited: bool = False
                          ) -> Tuple[List[Tuple[str, float]], Dict[str, int]]:
        """Drop self-citations + already-cited (unless shown) + duplicates by normalized title."""
        exclude = set(exclude_ids or [])
        self_id = self.detect_self(citing_title)
        if self_id:
            exclude.add(self_id)
        kept: List[Tuple[str, float]] = []
        seen_titles: set = set()
        dropped_self = dropped_cited = dropped_dup = 0
        for cid, score in candidates:
            if cid == self_id:
                dropped_self += 1
                continue
            if cid in exclude:
                if show_already_cited:
                    kept.append((cid, score))
                else:
                    dropped_cited += 1
                continue
            p = self.papers.get(cid)
            tkey = normalize_title(p.title) if p else cid
            if tkey in seen_titles:
                dropped_dup += 1
                continue
            seen_titles.add(tkey)
            kept.append((cid, score))
        stats = {"dropped_self": dropped_self, "dropped_cited": dropped_cited, "dropped_dup": dropped_dup}
        return kept, stats

    # ---- accessors ----------------------------------------------------------
    def get(self, paper_id: str) -> Optional[Paper]:
        return self.papers.get(paper_id)

    def meta(self, ids: List[str]) -> List[Dict]:
        return [self.papers[i].to_dict() for i in ids if i in self.papers]


__all__ = ["CiteEngine", "normalize_title"]
