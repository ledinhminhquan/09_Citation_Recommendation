"""Lightweight hyper-parameter search for the citation retriever.

A small grid over the learning rate (the most impactful knob for contrastive
fine-tuning). Each trial fine-tunes on a capped slice and scores Recall@10 on the
held-out citation eval set; the best LR is reported. Heavy training is delegated
to ``train_retriever`` (lazy imports there).
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger

logger = get_logger(__name__)

_DEFAULT_LRS: List[float] = [1e-5, 2e-5, 3e-5]


def tune_retriever(cfg: AppConfig, n_trials: int = 3, limit: Optional[int] = 8000,
                   lrs: Optional[List[float]] = None) -> Dict:
    from .train_retriever import train_retriever
    lrs = (lrs or _DEFAULT_LRS)[:n_trials]
    trials: List[Dict] = []
    best = None
    for lr in lrs:
        cfg.model.learning_rate = float(lr)
        try:
            res = train_retriever(cfg, limit=limit, resume=False)
            score = (res.get("metrics") or {}).get("citerec_cosine_recall@10") \
                or (res.get("metrics") or {}).get("citerec_cosine_ndcg@10") or 0.0
        except Exception as exc:
            logger.warning("trial lr=%s failed (%s)", lr, exc)
            score = 0.0
            res = {"error": str(exc)}
        trial = {"lr": lr, "score": round(float(score), 4), "version": res.get("version")}
        trials.append(trial)
        if best is None or trial["score"] > best["score"]:
            best = trial
    out = {"trials": trials, "best": best}
    d = run_dir() / "tune"
    d.mkdir(parents=True, exist_ok=True)
    (d / "tune.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


__all__ = ["tune_retriever"]
