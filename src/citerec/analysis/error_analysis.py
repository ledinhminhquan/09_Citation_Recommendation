"""Retrieval error analysis: per-query wins/losses of the dense (TF-IDF) retriever
vs BM25 on the citation-recommendation eval set.

For each held-out citation query (a masked LOCAL context, or a citing paper in
GLOBAL eval) we compute the rank of the gold *cited* paper under the dense
retriever and under BM25 — surfacing where the trained/dense model recommends the
right reference higher than BM25 (wins), where BM25 wins (losses), and the queries
neither solves (failure cases). Also reports aggregate Recall@10 / MRR@10 deltas.

Runs fully offline: forces the seed citation graph (``use_hf_cite=False``,
``use_hf_corpus=False``) and a TF-IDF dense retriever over the seed corpus.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Set, Tuple

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger, utc_stamp

logger = get_logger(__name__)

_K = 10


def _rank_of(hits, relevant: Set[str]) -> int:
    """1-based rank of the first relevant id in hits, else 0 (not found)."""
    for i, h in enumerate(hits, start=1):
        cid = h[0] if isinstance(h, (tuple, list)) else h
        if cid in relevant:
            return i
    return 0


def _recall_at_k(hits, relevant: Set[str], k: int = _K) -> float:
    if not relevant:
        return 0.0
    got = {(h[0] if isinstance(h, (tuple, list)) else h) for h in hits[:k]}
    return len(got & relevant) / len(relevant)


def _rr(rank: int) -> float:
    return 1.0 / rank if rank else 0.0


def error_analysis(cfg: AppConfig = None, limit: Optional[int] = None, save: bool = True) -> Dict:
    """Compare the dense/TF-IDF retriever against BM25 per citation query.

    Uses ``build_training_data(cfg)`` for the eval set. Degrades gracefully —
    any failure is logged and returns a stub dict rather than raising.
    """
    cfg = cfg or AppConfig()
    # Force the offline seed citation graph + seed corpus for determinism.
    cfg.data.use_hf_corpus = False
    cfg.data.use_hf_cite = False

    try:
        from ..data.citation_pairs import build_training_data  # lazy
        from ..models.bm25 import BM25Retriever                # lazy (pure python)
        from ..models.retriever import load_dense_retriever    # lazy (sklearn inside)
    except Exception as exc:
        logger.warning("error_analysis: imports unavailable (%s)", exc)
        return _stub(str(exc), save)

    try:
        data = build_training_data(cfg, limit=None)
        ev = data.get("eval", {})
        queries: Dict[str, str] = ev.get("queries", {})
        corpus_d: Dict[str, str] = ev.get("corpus", {})
        relevant: Dict[str, Set[str]] = {q: set(r) for q, r in ev.get("relevant", {}).items()}
    except Exception as exc:
        logger.warning("error_analysis: could not build eval data (%s)", exc)
        return _stub(str(exc), save)

    if limit:
        qids = list(queries)[:limit]
        queries = {q: queries[q] for q in qids}

    if not queries or not corpus_d:
        logger.info("error_analysis: empty eval set (queries=%d corpus=%d)", len(queries), len(corpus_d))
        return _stub("empty eval set", save, source=data.get("source", "?"),
                     n_queries=len(queries), n_corpus=len(corpus_d))

    try:
        bm25 = BM25Retriever().index(corpus_d)
        dense = load_dense_retriever(cfg.model, prefer="tfidf")
        dense.build_index(corpus_d)
    except Exception as exc:
        logger.warning("error_analysis: retriever build failed (%s)", exc)
        return _stub(str(exc), save, source=data.get("source", "?"),
                     n_queries=len(queries), n_corpus=len(corpus_d))

    dense_wins = bm25_wins = ties = both_fail = 0
    examples: List[Dict] = []
    d_recall_sum = b_recall_sum = d_rr_sum = b_rr_sum = 0.0
    n = 0

    for qid, q in queries.items():
        rel = relevant.get(qid, set())
        if not rel:
            continue
        n += 1
        try:
            d_hits = dense.search(q, _K)
        except Exception:
            d_hits = []
        b_hits = bm25.search(q, _K)

        dr = _rank_of(d_hits, rel)
        br = _rank_of(b_hits, rel)
        d_recall_sum += _recall_at_k(d_hits, rel, _K)
        b_recall_sum += _recall_at_k(b_hits, rel, _K)
        d_rr_sum += _rr(dr)
        b_rr_sum += _rr(br)

        d_pos = dr if dr else 999
        b_pos = br if br else 999
        gold = sorted(rel)[0]
        case = None
        if d_pos == 999 and b_pos == 999:
            both_fail += 1
            case = "both_fail"
        elif d_pos < b_pos:
            dense_wins += 1
            case = "dense_wins"
        elif b_pos < d_pos:
            bm25_wins += 1
            case = "bm25_wins"
        else:
            ties += 1
        # capture a few illustrative non-tie cases (losses + failures most useful)
        if case in ("bm25_wins", "both_fail", "dense_wins") and len(examples) < 12:
            examples.append({"qid": qid, "query": (q or "")[:160], "gold": gold,
                             "model_rank": dr, "bm25_rank": br, "case": case})

    nn = max(1, n)
    d_recall = round(d_recall_sum / nn, 4)
    b_recall = round(b_recall_sum / nn, 4)
    d_mrr = round(d_rr_sum / nn, 4)
    b_mrr = round(b_rr_sum / nn, 4)

    result = {
        "source": data.get("source", "?"),
        "retriever": getattr(dense, "name", "?"),
        "retriever_version": getattr(dense, "version", "?"),
        "n_queries": n, "n_corpus": len(corpus_d),
        "dense_wins": dense_wins, "bm25_wins": bm25_wins, "ties": ties, "both_fail": both_fail,
        "aggregate": {
            "model_recall@10": d_recall, "bm25_recall@10": b_recall,
            "recall@10_delta": round(d_recall - b_recall, 4),
            "model_mrr@10": d_mrr, "bm25_mrr@10": b_mrr,
            "mrr@10_delta": round(d_mrr - b_mrr, 4),
            "beats_bm25": bool(d_recall >= b_recall),
        },
        "examples": examples,
    }
    if save:
        _save(result)
    logger.info("error analysis: dense_wins=%d bm25_wins=%d ties=%d both_fail=%d (recall@10 model=%.3f bm25=%.3f)",
                dense_wins, bm25_wins, ties, both_fail, d_recall, b_recall)
    return result


def _stub(error: str, save: bool, **extra) -> Dict:
    result = {"retriever": "?", "n_queries": 0, "n_corpus": 0,
              "dense_wins": 0, "bm25_wins": 0, "ties": 0, "both_fail": 0,
              "aggregate": {"model_recall@10": 0.0, "bm25_recall@10": 0.0, "recall@10_delta": 0.0,
                            "model_mrr@10": 0.0, "bm25_mrr@10": 0.0, "mrr@10_delta": 0.0,
                            "beats_bm25": False},
              "examples": [], "error": error}
    result.update(extra)
    if save:
        _save(result)
    return result


def _save(result: Dict) -> None:
    try:
        d = run_dir() / "error_analysis"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"errors-{utc_stamp()}.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        (d / "latest.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        logger.info("error_analysis: could not save (%s)", exc)


__all__ = ["error_analysis"]
