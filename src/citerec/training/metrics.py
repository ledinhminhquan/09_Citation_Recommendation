"""Citation-recommendation IR metrics — Recall@k (=Hits@k), MRR, MAP@k, nDCG@k.

Computed over ``(queries, relevant)`` by running a ``search_fn(query, k)`` that
returns ranked document ids (or ``(id, score)`` tuples). Supports both LOCAL
(single relevant paper) and GLOBAL (multi-relevant reference set) evaluation —
Recall@k and nDCG@k normalize by the number of relevant docs, MAP@k averages
precision over the relevant set.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Set


def _ids(hits) -> List[str]:
    return [h[0] if isinstance(h, (tuple, list)) else h for h in hits]


def _dcg(ranked: List[str], rel: Set[str], k: int) -> float:
    return sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in rel)


def _ap(ranked: List[str], rel: Set[str], k: int) -> float:
    """Average precision@k for a (possibly multi-relevant) query."""
    hits = 0
    score = 0.0
    for i, d in enumerate(ranked[:k], start=1):
        if d in rel:
            hits += 1
            score += hits / i
    return score / min(len(rel), k) if rel else 0.0


def evaluate_ir(search_fn: Callable, queries: Dict[str, str], relevant: Dict[str, Set[str]],
                ks: List[int] = (1, 5, 10, 20, 50), mrr_k: int = 10, map_k: int = 10,
                ndcg_k: int = 10) -> Dict:
    ks = sorted(set(ks))
    max_k = max(max(ks), mrr_k, map_k, ndcg_k)
    recall = {k: 0.0 for k in ks}
    mrr = ndcg = mapk = 0.0
    n = 0
    for qid, query in queries.items():
        rel = relevant.get(qid, set())
        if not rel:
            continue
        n += 1
        ranked = _ids(search_fn(query, max_k))
        for k in ks:
            n_hit = sum(1 for d in ranked[:k] if d in rel)
            recall[k] += n_hit / len(rel)               # multi-relevant aware
        rr = 0.0
        for rank, d in enumerate(ranked[:mrr_k], start=1):
            if d in rel:
                rr = 1.0 / rank
                break
        mrr += rr
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), ndcg_k))) or 1.0
        ndcg += _dcg(ranked, rel, ndcg_k) / idcg
        mapk += _ap(ranked, rel, map_k)
    n = max(1, n)
    out = {f"recall@{k}": round(recall[k] / n, 4) for k in ks}
    out[f"mrr@{mrr_k}"] = round(mrr / n, 4)
    out[f"map@{map_k}"] = round(mapk / n, 4)
    out[f"ndcg@{ndcg_k}"] = round(ndcg / n, 4)
    out["n_queries"] = n
    return out


__all__ = ["evaluate_ir"]
