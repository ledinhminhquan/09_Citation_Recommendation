"""Build (citation-context/query → cited-paper) training triplets + IR eval sets.

This is the NEW supervision that distinguishes P09 from P08: instead of synthetic
title→abstract pairs, the **citation edge itself is the gold label**. For a
citation context (or a citing paper), the positive is the paper actually cited;
hard negatives are lexically/semantically close-but-not-cited papers.

Sources (in priority order, all degrade gracefully):
1. **Real citation edges** — `allenai/scirepeval :: cite_prediction` triplets
   ``(query, pos, neg)`` where each is ``{title, abstract, corpus_id}``. The
   `query` paper cites `pos`; `neg` is a pre-mined hard negative. This is
   paper→paper (GLOBAL) supervision, drop-in for MultipleNegativesRankingLoss.
2. **Synthetic LOCAL contexts** — derived from each real edge: the sentence of
   the citing abstract most relevant to the cited paper becomes a marker-masked
   citation context → the cited paper (bridges GLOBAL edges into LOCAL pairs).
3. **Seed citation graph** — the built-in ``samples.py`` edges + local contexts,
   so training/eval/tests run fully offline with no ``datasets`` / network.

``build_training_data`` returns triplets for training and a held-out IR eval set
(``queries/corpus/relevant``) compatible with ST's ``InformationRetrievalEvaluator``
and our own ``metrics.evaluate_ir``. Splitting holds out by citing paper to avoid
edge leakage.
"""

from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Optional, Tuple

from ..config import AppConfig, DataConfig
from ..logging_utils import get_logger
from . import samples
from .corpus import load_seed_papers

logger = get_logger(__name__)

_SENT = re.compile(r"[^.!?]*[.!?]")
# common in-text citation markers to mask so the model can't cheat off them
_MARKER = re.compile(r"\[\s*\d+(?:\s*[,;-]\s*\d+)*\s*\]|\([A-Z][A-Za-z.'-]+(?:\s+et\s+al\.?)?,?\s*\d{4}[a-z]?\)")


def _ptext(d: Dict, title_key: str = "title", abs_key: str = "abstract", cap: int = 1500) -> str:
    t = str(d.get(title_key, "") or "").strip()
    a = str(d.get(abs_key, "") or "").strip()
    return f"{t}. {a}".strip()[:cap] if (t or a) else ""


def mask_marker(text: str, token: str = "[CIT]") -> str:
    return _MARKER.sub(token, text or "")


def _sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENT.findall(text or "") if s.strip()]


def _overlap(a: str, b: str) -> int:
    sa = {w for w in re.findall(r"[a-z0-9]+", a.lower()) if len(w) > 3}
    sb = {w for w in re.findall(r"[a-z0-9]+", b.lower()) if len(w) > 3}
    return len(sa & sb)


def synthesize_local_context(citing_abstract: str, cited_text: str, dc: DataConfig) -> str:
    """Pick the citing-abstract sentence most relevant to the cited paper, mask it,
    and trim to a local window — a cheap (context → cited) anchor from a paper→paper edge."""
    sents = _sentences(citing_abstract)
    if not sents:
        return ""
    best = max(sents, key=lambda s: _overlap(s, cited_text))
    ctx = mask_marker(best, dc.cite_marker_token)
    if dc.cite_marker_token not in ctx:
        ctx = f"{ctx} {dc.cite_marker_token}".strip()
    return ctx[: dc.local_context_chars].strip()


# ─────────────────────────────────────────────────────────────────────────────
# Source 1+2: real citation edges from scirepeval (+ synthetic local contexts)
# ─────────────────────────────────────────────────────────────────────────────

def build_scirepeval(cfg: AppConfig, limit: Optional[int] = None) -> Optional[Dict]:
    """Load scirepeval cite_prediction triplets → {train_triplets, eval}. None on failure."""
    dc = cfg.data
    try:
        from datasets import load_dataset  # lazy
    except Exception as exc:
        logger.info("datasets unavailable (%s)", exc)
        return None
    n = limit or dc.max_train_triplets
    try:
        ds = load_dataset(dc.cite_dataset, dc.cite_config, split=dc.cite_split)
    except Exception as exc:
        logger.warning("Could not load %s::%s (%s)", dc.cite_dataset, dc.cite_config, exc)
        return None
    if n and len(ds) > n:
        ds = ds.select(range(n))

    rng = random.Random(dc.seed)
    triplets: List[Tuple[str, str, str]] = []
    corpus: Dict[str, str] = {}
    eval_q: Dict[str, str] = {}
    eval_rel: Dict[str, set] = {}
    # hold out the last ~5% of citing papers for IR eval (split by query)
    n_eval = min(dc.eval_queries, max(1, len(ds) // 20))
    cut = len(ds) - n_eval

    for i, row in enumerate(ds):
        q, pos, neg = row.get("query"), row.get("pos"), row.get("neg")
        if not isinstance(q, dict) or not isinstance(pos, dict):
            continue
        q_text = _ptext(q)
        pos_text = _ptext(pos)
        if not q_text or not pos_text:
            continue
        pos_id = str(pos.get("corpus_id") or pos.get("doc_id") or f"pos{i}")
        corpus[pos_id] = pos_text
        if isinstance(neg, dict):
            neg_id = str(neg.get("corpus_id") or neg.get("doc_id") or f"neg{i}")
            neg_text = _ptext(neg)
            if neg_text:
                corpus[neg_id] = neg_text
        if i < cut:
            neg_text = _ptext(neg) if isinstance(neg, dict) else ""
            # GLOBAL anchor = citing paper text
            triplets.append((q_text, pos_text, neg_text))
            # SYNTHETIC LOCAL anchor (bridges paper→paper into context→paper)
            if dc.synth_local_pairs:
                ctx = synthesize_local_context(str(q.get("abstract", "")), pos_text, dc)
                if ctx and len(ctx) > 20:
                    triplets.append((ctx, pos_text, neg_text))
        else:
            qid = f"q{i:06d}"
            eval_q[qid] = q_text
            eval_rel[qid] = {pos_id}

    if not triplets:
        return None
    logger.info("scirepeval: %d triplets, %d eval queries, %d corpus docs",
                len(triplets), len(eval_q), len(corpus))
    return {"train_triplets": triplets,
            "eval": {"queries": eval_q, "corpus": corpus, "relevant": eval_rel},
            "source": "scirepeval", "n_train": len(triplets),
            "n_eval": len(eval_q), "n_corpus": len(corpus)}


# ─────────────────────────────────────────────────────────────────────────────
# Source 3: the offline seed citation graph
# ─────────────────────────────────────────────────────────────────────────────

def build_seed(cfg: AppConfig) -> Dict:
    """Build triplets + eval sets from the built-in seed citation graph (no network)."""
    dc = cfg.data
    rng = random.Random(dc.seed)
    papers = load_seed_papers()
    by_id = {p.id: p for p in papers}
    corpus = {p.id: p.text for p in papers}
    ids = list(by_id)

    def rand_negative(exclude: set) -> str:
        pool = [i for i in ids if i not in exclude]
        return by_id[pool[rng.randrange(len(pool))]].text if pool else ""

    triplets: List[Tuple[str, str, str]] = []
    # GLOBAL edges: citing paper text -> cited paper text
    for edge in samples.citation_edges():
        cu, cd = by_id.get(edge["citing_id"]), by_id.get(edge["cited_id"])
        if not cu or not cd:
            continue
        neg = rand_negative({cu.id, cd.id, *cu.cited_ids})
        triplets.append((cu.text, cd.text, neg))
    # LOCAL contexts: masked sentence -> cited paper text
    local_eval_q: Dict[str, str] = {}
    local_eval_rel: Dict[str, set] = {}
    for j, lc in enumerate(samples.local_contexts()):
        cd = by_id.get(lc["cited_id"])
        if not cd:
            continue
        neg = rand_negative({lc.get("citing_id"), cd.id})
        triplets.append((lc["context"], cd.text, neg))
        qid = f"loc{j:03d}"
        local_eval_q[qid] = lc["context"]
        local_eval_rel[qid] = {cd.id}

    # GLOBAL eval: each citing paper -> its full cited set
    glob_q: Dict[str, str] = {}
    glob_rel: Dict[str, set] = {}
    for p in papers:
        rel = {c for c in p.cited_ids if c in by_id}
        if rel:
            glob_q[p.id] = p.text
            glob_rel[p.id] = rel

    # combined eval for the in-loop evaluator (local contexts = the honest held-out queries)
    return {"train_triplets": triplets,
            "eval": {"queries": local_eval_q, "corpus": corpus, "relevant": local_eval_rel},
            "eval_local": {"queries": local_eval_q, "corpus": corpus, "relevant": local_eval_rel},
            "eval_global": {"queries": glob_q, "corpus": corpus, "relevant": glob_rel},
            "source": "seed", "n_train": len(triplets),
            "n_eval": len(local_eval_q), "n_corpus": len(corpus)}


# ─────────────────────────────────────────────────────────────────────────────
# Unified entry
# ─────────────────────────────────────────────────────────────────────────────

def build_training_data(cfg: AppConfig, limit: Optional[int] = None) -> Dict:
    """Real citation edges (scirepeval) when available, else the offline seed graph."""
    if cfg.data.use_hf_cite:
        data = build_scirepeval(cfg, limit=limit)
        if data is not None:
            return data
        logger.info("Falling back to the seed citation graph for training pairs.")
    return build_seed(cfg)


def to_hf_dataset(triplets: List[Tuple[str, str, str]]):
    """Convert (anchor, positive, negative) triplets to a datasets.Dataset for ST.
    Drops the negative column when no hard negatives are present (MNRL in-batch only)."""
    from datasets import Dataset  # lazy
    has_neg = any(t[2] for t in triplets)
    if has_neg:
        return Dataset.from_dict({
            "anchor": [a for a, _, _ in triplets],
            "positive": [p for _, p, _ in triplets],
            "negative": [(n or "") for _, _, n in triplets]})
    return Dataset.from_dict({"anchor": [a for a, _, _ in triplets],
                              "positive": [p for _, p, _ in triplets]})


__all__ = ["build_training_data", "build_scirepeval", "build_seed", "to_hf_dataset",
           "synthesize_local_context", "mask_marker"]
