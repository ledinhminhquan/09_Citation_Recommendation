"""Candidate-paper corpus loading + normalization.

Loads the pool of papers we recommend FROM — a configurable HF dataset
(`gfissore/arxiv-abstracts-2021`, CC0) or the built-in seed corpus when the
dataset / network is unavailable. Each record is normalized to a ``Paper`` with a
combined ``text`` field for indexing. ``datasets`` is imported lazily so the
package + tests run with only core deps.

The arXiv corpus has **no citation edges** (it is pure metadata), so it is the
*candidate pool* only; the gold citation supervision comes from a citation
dataset (see ``citation_pairs.py``). The seed corpus (``samples.py``) *does*
carry a hand-set citation graph, which powers the fully-offline eval/demo/tests.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..config import AppConfig, DataConfig
from ..logging_utils import get_logger
from . import samples

logger = get_logger(__name__)


@dataclass
class Paper:
    id: str
    title: str
    abstract: str
    authors: str = ""
    year: Optional[int] = None
    categories: List[str] = field(default_factory=list)
    cited_ids: List[str] = field(default_factory=list)   # seed-graph edges (empty for arXiv corpus)

    @property
    def text(self) -> str:
        return f"{self.title}. {self.abstract}".strip()

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "title": self.title, "abstract": self.abstract,
                "authors": self.authors, "year": self.year,
                "categories": self.categories, "cited_ids": self.cited_ids}


def _split_categories(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(c).strip() for c in value if str(c).strip()]
    return [c for c in re.split(r"[\s,;|]+", str(value)) if c.strip()]


_YEAR = re.compile(r"\b(19|20)\d{2}\b")


def _parse_year(record: Dict, dc: DataConfig) -> Optional[int]:
    """Best-effort year: from the `versions` field, else the arXiv id (YYMM.x), else None."""
    versions = record.get(dc.versions_col)
    if isinstance(versions, (list, tuple)) and versions:
        for v in versions:
            m = _YEAR.search(str(v))
            if m:
                return int(m.group(0))
    rid = str(record.get("id", ""))
    m = re.match(r"(\d{2})(\d{2})\.", rid)            # new arXiv id: YYMM.NNNNN
    if m:
        yy = int(m.group(1))
        return 2000 + yy if yy < 90 else 1900 + yy
    return None


def _from_records(records: List[Dict], dc: DataConfig) -> List[Paper]:
    out: List[Paper] = []
    for i, r in enumerate(records):
        title = str(r.get(dc.title_col, "") or "").strip()
        abstract = str(r.get(dc.abstract_col, "") or "").strip()
        if not title and not abstract:
            continue
        cats = _split_categories(r.get(dc.category_col))
        pid = str(r.get("id") or f"p{i:06d}").strip()
        out.append(Paper(id=pid, title=title, abstract=abstract[:2000],
                         authors=str(r.get(dc.authors_col, "") or "").strip()[:300],
                         year=_parse_year(r, dc), categories=cats,
                         cited_ids=list(r.get("cited_ids", []) or [])))
    return out


def load_seed_papers() -> List[Paper]:
    """The built-in seed corpus WITH its hand-set citation graph (offline ground truth)."""
    dc = DataConfig()
    out: List[Paper] = []
    for r in samples.papers():
        out.append(Paper(id=r["id"], title=r["title"], abstract=r["abstract"],
                         authors=r.get("authors", ""), year=r.get("year"),
                         categories=_split_categories(r.get("categories")),
                         cited_ids=list(r.get("cited_ids", []))))
    return out


def load_corpus(cfg: AppConfig) -> List[Paper]:
    """Candidate-paper pool: the HF arXiv corpus when available, else the seed corpus."""
    dc = cfg.data
    if dc.use_hf_corpus:
        try:
            from datasets import load_dataset  # lazy
            ds = load_dataset(dc.hf_corpus, dc.hf_corpus_config or None, split=dc.hf_corpus_split)
            if dc.corpus_limit and len(ds) > dc.corpus_limit:
                ds = ds.select(range(dc.corpus_limit))
            papers = _from_records([dict(r) for r in ds], dc)
            if papers:
                logger.info("Loaded %d candidate papers from %s", len(papers), dc.hf_corpus)
                return papers
        except Exception as exc:
            logger.warning("Could not load HF corpus %s (%s); using seed corpus.", dc.hf_corpus, exc)
    papers = load_seed_papers()
    logger.info("Using built-in seed corpus (%d papers, with citation graph)", len(papers))
    return papers


def primary_field(categories: List[str]) -> str:
    return categories[0] if categories else "unknown"


__all__ = ["Paper", "load_corpus", "load_seed_papers", "primary_field"]
