"""Prefetch + sanity-check the datasets (no large files committed).

Downloads/caches the candidate corpus (`gfissore/arxiv-abstracts-2021`), the
citation-edge training source (`allenai/scirepeval :: cite_prediction`) and the
held-out IR eval set (`BeIR/scidocs`), reporting what is reachable. Everything
degrades gracefully: if `datasets`/network is unavailable the system uses the
built-in seed corpus, so this script is a convenience, not a requirement.
"""

from __future__ import annotations

from typing import Any, Dict

from ..config import AppConfig
from ..logging_utils import get_logger

logger = get_logger(__name__)


def _probe(loader) -> Dict[str, Any]:
    try:
        return {"ok": True, **loader()}
    except Exception as exc:  # pragma: no cover - network dependent
        return {"ok": False, "error": str(exc)}


def download_all(cfg: AppConfig) -> Dict[str, Any]:
    out: Dict[str, Any] = {"corpus": {}, "citation": {}, "ir_eval": {}, "seed": {}}

    # Use STREAMING probes — read just the first row to confirm reachability + schema,
    # WITHOUT downloading the full (multi-GB) datasets. The notebook/training path does
    # the real (cached) load later.
    def load_corpus_probe():
        from datasets import load_dataset
        dc = cfg.data
        ds = load_dataset(dc.hf_corpus, dc.hf_corpus_config or None, split=dc.hf_corpus_split,
                          streaming=True)
        first = next(iter(ds))
        return {"dataset": dc.hf_corpus, "reachable": True, "columns": list(first.keys())}

    def load_cite_probe():
        from datasets import load_dataset
        dc = cfg.data
        ds = load_dataset(dc.cite_dataset, dc.cite_config, split=dc.cite_split, streaming=True)
        first = next(iter(ds))
        return {"dataset": f"{dc.cite_dataset}::{dc.cite_config}", "reachable": True,
                "columns": list(first.keys())}

    def load_eval_probe():
        from datasets import load_dataset
        dc = cfg.data
        ds = load_dataset(dc.ir_eval_dataset, "corpus", split="corpus", streaming=True)
        first = next(iter(ds))
        return {"dataset": dc.ir_eval_dataset, "reachable": True, "columns": list(first.keys())}

    out["corpus"] = _probe(load_corpus_probe)
    out["citation"] = _probe(load_cite_probe)
    out["ir_eval"] = _probe(load_eval_probe)

    # the always-available offline seed
    from .corpus import load_seed_papers
    from . import samples
    papers = load_seed_papers()
    out["seed"] = {"ok": True, "papers": len(papers),
                   "citation_edges": len(samples.citation_edges()),
                   "local_contexts": len(samples.local_contexts())}
    logger.info("download_all: corpus=%s citation=%s eval=%s seed=%d papers",
                out["corpus"].get("ok"), out["citation"].get("ok"),
                out["ir_eval"].get("ok"), out["seed"]["papers"])
    return out


__all__ = ["download_all"]
