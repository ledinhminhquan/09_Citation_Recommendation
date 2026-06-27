"""Collect generated run artifacts into one dict for the report + slides generators.

Reads the JSON written under ``run_dir()`` by the training / analysis / monitoring
layers — held-out IR eval (``eval/latest.json``), latency benchmark, error
analysis, tuning best, drift monitoring — plus the trained-model metadata from
the model registry. Every read is defensive: a missing or malformed file yields
``None`` (or ``{}``) so the report/slides degrade to placeholders instead of
crashing. No heavy deps; pure stdlib + config + registry.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from ..config import AppConfig, run_dir
from ..models.model_registry import read_metadata, resolve_latest


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return None


def load_artifacts(cfg: AppConfig) -> Dict[str, Any]:
    """Best-effort load of every run artifact. Missing files -> ``None``/``{}``."""
    rd = run_dir()
    arts: Dict[str, Any] = {
        # held-out IR eval (retriever vs BM25 vs zero-shot; Recall/MRR/MAP/nDCG; LOCAL/GLOBAL)
        "eval": _load_json(rd / "eval" / "latest.json"),
        # per-query dense-vs-BM25 win/loss breakdown + citation-rec error modes
        "error_analysis": _load_json(rd / "error_analysis" / "latest.json"),
        # latency benchmark: prefetch / rerank / total p50,p95
        "benchmark": (_load_json(rd / "benchmark" / "latest.json")
                      or _load_json(rd / "analysis" / "latency.json")
                      or _load_json(rd / "latency" / "latest.json")),
        # hyper-parameter / threshold tuning best trial
        "tune": (_load_json(rd / "tune" / "tune.json")
                 or _load_json(rd / "tune" / "best.json")),
        # drift / monitoring snapshot
        "monitoring": (_load_json(rd / "monitoring" / "latest.json")
                       or _load_json(rd / "monitoring" / "drift.json")),
    }
    # trained-retriever metadata (version, base_model, metrics) from the registry
    try:
        latest = resolve_latest(cfg.model.output_dir)
        arts["model_meta"] = read_metadata(latest) if latest else {}
    except Exception:
        arts["model_meta"] = {}
    return arts


# ─────────────────────────────────────────────────────────────────────────────
# Safe getters — every one tolerates a missing artifact and returns a default.
# ─────────────────────────────────────────────────────────────────────────────

def _num(v: Any) -> Optional[float]:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def eval_metric(arts: Dict[str, Any], stage: str, key: str) -> Optional[float]:
    """Pull a single metric, e.g. ``eval_metric(arts, "model", "recall@10")``.

    ``stage`` ∈ {"model", "bm25", "zero_shot_base"}. Returns ``None`` when the
    eval artifact or the requested metric is absent.
    """
    ev = arts.get("eval") or {}
    block = ev.get(stage) or {}
    return _num(block.get(key))


def global_metric(arts: Dict[str, Any], stage: str, key: str) -> Optional[float]:
    """Same as :func:`eval_metric` but for the optional GLOBAL multi-relevant block."""
    g = (arts.get("eval") or {}).get("global") or {}
    block = g.get(stage) or {}
    return _num(block.get(key))


def has_eval(arts: Dict[str, Any]) -> bool:
    ev = arts.get("eval") or {}
    return bool(ev.get("model"))


def beats_bm25(arts: Dict[str, Any]) -> Optional[bool]:
    summ = (arts.get("eval") or {}).get("summary") or {}
    v = summ.get("beats_bm25")
    return bool(v) if isinstance(v, bool) else None


def model_version(arts: Dict[str, Any]) -> str:
    mv = arts.get("model_meta") or {}
    return str(mv.get("version") or "untrained (zero-shot / TF-IDF fallback)")


def base_model(arts: Dict[str, Any]) -> str:
    mv = arts.get("model_meta") or {}
    return str(mv.get("base_model") or "BAAI/bge-small-en-v1.5")


def latency(arts: Dict[str, Any], key: str = "total", pct: str = "p50") -> Optional[float]:
    """Latency percentile for a stage, e.g. ``latency(arts, "rerank", "p95")``.

    Tolerates a few benchmark shapes: ``{"total": {"p50":..}}`` or
    ``{"timings_ms": {"total": {"p50":..}}}`` or a flat ``{"total_p50":..}``.
    """
    b = arts.get("benchmark") or {}
    block = b.get("timings_ms") or b
    stage = block.get(key)
    if isinstance(stage, dict):
        return _num(stage.get(pct))
    return _num(b.get(f"{key}_{pct}"))


def read_doc(name: str) -> str:
    """Load a docs/*.md section if present (P09 keeps content self-contained, so
    this usually returns '' — the report supplies built-in section text)."""
    p = repo_root() / "docs" / name
    try:
        return p.read_text(encoding="utf-8")
    except Exception:
        return ""


__all__ = [
    "load_artifacts", "read_doc", "repo_root",
    "eval_metric", "global_metric", "has_eval", "beats_bm25",
    "model_version", "base_model", "latency",
]
