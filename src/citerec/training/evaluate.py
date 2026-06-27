"""Evaluate the citation retriever vs baselines on held-out citation edges.

Compares the main retriever (fine-tuned dense when available, else TF-IDF) against
the **BM25** prefetch baseline and, when a fine-tuned model exists, the
**zero-shot base** encoder — the comparison that shows fine-tuning on real
citation edges helps. Reports Recall@k / MRR / MAP / nDCG (see metrics.py).
"""

from __future__ import annotations

import json
from typing import Dict, Optional

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger, utc_stamp
from ..models.bm25 import BM25Retriever
from ..models.model_registry import resolve_latest
from ..models.retriever import DenseRetriever, load_dense_retriever
from ..data.citation_pairs import build_training_data
from . import metrics as M

logger = get_logger(__name__)


def _limit_queries(queries: Dict, n: Optional[int]) -> Dict:
    if not n or n >= len(queries):
        return queries
    return dict(list(queries.items())[:n])


def evaluate(cfg: AppConfig, limit: Optional[int] = None, save: bool = True) -> Dict:
    data = build_training_data(cfg, limit=None)
    ev = data["eval"]
    queries = _limit_queries(ev["queries"], limit)
    corpus_d, relevant = ev["corpus"], ev["relevant"]
    result: Dict = {"source": data["source"], "n_corpus": len(corpus_d), "n_queries": len(queries)}

    if not queries:
        result["summary"] = {"note": "no eval queries available"}
        return result

    bm25 = BM25Retriever().index(corpus_d)
    result["bm25"] = M.evaluate_ir(lambda q, k: bm25.search(q, k), queries, relevant)

    dense = load_dense_retriever(cfg.model, prefer="dense")
    dense.build_index(corpus_d)
    result["model_name"] = dense.name
    result["model"] = M.evaluate_ir(lambda q, k: dense.search(q, k), queries, relevant)
    trained = (resolve_latest(cfg.model.output_dir) is not None) and dense.name == "dense"
    result["trained_model"] = trained

    if trained:
        try:
            base = DenseRetriever.from_pretrained(cfg.model.base_model, cfg.model)
            base.build_index(corpus_d)
            result["zero_shot_base"] = M.evaluate_ir(lambda q, k: base.search(q, k), queries, relevant)
        except Exception as exc:
            logger.info("zero-shot base eval skipped (%s)", exc)

    # optional GLOBAL eval (seed path provides a separate multi-relevant set)
    if "eval_global" in data and data["eval_global"]["queries"]:
        g = data["eval_global"]
        result["global"] = {
            "bm25": M.evaluate_ir(lambda q, k: bm25.search(q, k), g["queries"], g["relevant"]),
            "model": M.evaluate_ir(lambda q, k: dense.search(q, k), g["queries"], g["relevant"]),
        }

    m, b = result["model"], result["bm25"]
    result["summary"] = {
        "retriever": dense.name, "trained_model": trained,
        "model_recall@10": m.get("recall@10"), "bm25_recall@10": b.get("recall@10"),
        "model_mrr@10": m.get("mrr@10"), "bm25_mrr@10": b.get("mrr@10"),
        "model_map@10": m.get("map@10"), "model_ndcg@10": m.get("ndcg@10"),
        "zero_shot_recall@10": result.get("zero_shot_base", {}).get("recall@10"),
        "beats_bm25": (m.get("recall@10", 0) >= b.get("recall@10", 0)),
    }
    if save:
        out = run_dir() / "eval"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"eval-{utc_stamp()}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (out / "latest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        logger.info("Eval saved: %s recall@10=%s vs bm25 %s", dense.name,
                    m.get("recall@10"), b.get("recall@10"))
    return result


__all__ = ["evaluate"]
