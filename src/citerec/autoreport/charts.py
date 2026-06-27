"""Matplotlib charts for the citation-recommendation report/slides.

Renders the central SciLit-style evidence from the held-out IR eval:
  * a **baseline-comparison** bar chart — fine-tuned retriever vs BM25 vs the
    zero-shot base encoder across Recall@10 / MRR@10 / MAP@10 / nDCG@10;
  * a **Recall@k curve** (R@1..R@50) — retriever vs BM25 — showing how the
    prefetcher's coverage grows with k (the prefetch-stage headline);
  * an optional per-query **wins** chart (dense vs BM25) from error analysis.

Returns saved PNG paths under ``run_dir()/report``. matplotlib is lazy-imported
inside a try/except; every chart degrades to ``None`` when it (or the data) is
unavailable so the report still builds.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..logging_utils import get_logger

logger = get_logger(__name__)

# palette
_BM25 = "#9aa7b4"      # grey-blue
_ZERO = "#d69e2e"      # amber
_MODEL = "#2b6cb0"     # blue


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _f(d: Dict[str, Any], key: str) -> Optional[float]:
    v = (d or {}).get(key)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def baseline_chart(eval_art: Dict[str, Any], out_path: Path) -> Optional[Path]:
    """Grouped bars: BM25 / zero-shot / fine-tuned retriever across 4 headline metrics."""
    if not eval_art or "model" not in eval_art:
        return None
    try:
        plt = _mpl()
        metrics = [("recall@10", "Recall@10"), ("mrr@10", "MRR@10"),
                   ("map@10", "MAP@10"), ("ndcg@10", "nDCG@10")]
        m = eval_art.get("model", {})
        b = eval_art.get("bm25", {})
        z = eval_art.get("zero_shot_base") or {}
        series = [("BM25", b, _BM25)]
        if z:
            series.append(("zero-shot base", z, _ZERO))
        series.append(("retriever (ft)", m, _MODEL))

        n = len(series)
        x = list(range(len(metrics)))
        width = 0.8 / n
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        for si, (label, data, color) in enumerate(series):
            vals = [(_f(data, k) or 0.0) for k, _ in metrics]
            offs = [i + (si - (n - 1) / 2) * width for i in x]
            bars = ax.bar(offs, vals, width=width, label=label, color=color)
            for rect, v in zip(bars, vals):
                if v > 0:
                    ax.text(rect.get_x() + rect.get_width() / 2, v + 0.012,
                            f"{v:.2f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in metrics])
        ax.set_ylim(0, 1)
        ax.set_ylabel("score")
        ax.set_title("Citation retrieval: fine-tuned vs baselines")
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        fig.savefig(out_path, dpi=130)
        plt.close(fig)
        return out_path
    except Exception as exc:
        logger.info("baseline_chart skipped (%s)", exc)
        return None


def recall_curve(eval_art: Dict[str, Any], out_path: Path) -> Optional[Path]:
    """Recall@k line plot (R@1..R@50) — retriever vs BM25 (prefetch coverage)."""
    if not eval_art or "model" not in eval_art:
        return None
    try:
        plt = _mpl()
        ks = [("recall@1", 1), ("recall@5", 5), ("recall@10", 10),
              ("recall@20", 20), ("recall@50", 50)]
        m = eval_art.get("model", {})
        b = eval_art.get("bm25", {})
        xs = [k for _, k in ks]
        my = [_f(m, key) for key, _ in ks]
        by = [_f(b, key) for key, _ in ks]
        # keep only positions present in both
        xs_m = [x for x, y in zip(xs, my) if y is not None]
        my = [y for y in my if y is not None]
        xs_b = [x for x, y in zip(xs, by) if y is not None]
        by = [y for y in by if y is not None]
        if not my:
            return None
        fig, ax = plt.subplots(figsize=(6.0, 3.6))
        ax.plot(xs_b, by, "o--", color=_BM25, label="BM25")
        ax.plot(xs_m, my, "o-", color=_MODEL, label="retriever (ft)")
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"@{k}" for k in xs])
        ax.set_ylim(0, 1)
        ax.set_xlabel("k (cut-off)")
        ax.set_ylabel("Recall@k (= Hits@k)")
        ax.set_title("Recall@k — prefetch coverage")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_path, dpi=130)
        plt.close(fig)
        return out_path
    except Exception as exc:
        logger.info("recall_curve skipped (%s)", exc)
        return None


def wins_chart(err_art: Dict[str, Any], out_path: Path) -> Optional[Path]:
    """Per-query breakdown: dense retriever wins vs BM25 wins vs ties vs both fail."""
    if not err_art or "dense_wins" not in err_art:
        return None
    try:
        plt = _mpl()
        keys = ["dense_wins", "bm25_wins", "ties", "both_fail"]
        vals = [err_art.get(k, 0) for k in keys]
        fig, ax = plt.subplots(figsize=(5.6, 3.4))
        ax.bar(["dense wins", "bm25 wins", "ties", "both fail"], vals,
               color=["#2f855a", "#dd6b20", "#a0aec0", "#c53030"])
        ax.set_ylabel("# queries")
        ax.set_title("Per-query: fine-tuned dense vs BM25")
        for i, v in enumerate(vals):
            ax.text(i, v, str(v), ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_path, dpi=130)
        plt.close(fig)
        return out_path
    except Exception as exc:
        logger.info("wins_chart skipped (%s)", exc)
        return None


def build_all(arts: Dict[str, Any], out_dir: Path) -> List[Tuple[str, Path]]:
    """Build every available chart; returns ``[(name, path), ...]`` (only the ones produced)."""
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        return []
    charts: List[Tuple[str, Path]] = []
    for name, fn, key in [("baseline", baseline_chart, "eval"),
                          ("recall", recall_curve, "eval"),
                          ("wins", wins_chart, "error_analysis")]:
        try:
            p = fn(arts.get(key) or {}, out_dir / f"{name}.png")
        except Exception as exc:
            logger.info("chart %s skipped (%s)", name, exc)
            p = None
        if p:
            charts.append((name, p))
    return charts


__all__ = ["baseline_chart", "recall_curve", "wins_chart", "build_all"]
