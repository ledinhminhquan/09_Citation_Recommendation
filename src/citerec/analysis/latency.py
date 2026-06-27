"""Latency benchmark: end-to-end citation-recommendation agent throughput.

Builds a single ``CitationAgent`` (TF-IDF + identity reranker over the seed
corpus, ``load_model=False`` so it stays offline/deterministic) and times
``.recommend()`` over a fixed mix of LOCAL citation contexts and GLOBAL
query-paper inputs. Reports p50 / p95 / p99 / mean of the job ``latency_ms``,
throughput, and how often each decision (D1..D5) fires — a cheap, reproducible
performance profile of the agent FSM.
"""

from __future__ import annotations

import json
import time
from typing import Dict, List

import numpy as np

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger, utc_stamp

logger = get_logger(__name__)

# Fixed LOCAL citation contexts (manuscript sentences needing a citation) — these
# mirror the seed local-context style and exercise the LOCAL branch of D1.
_LOCAL_CONTEXTS: List[str] = [
    "Our encoder is built entirely on self-attention, dispensing with recurrence [CIT].",
    "We initialize from a deep bidirectional transformer pre-trained with masked language modeling [CIT].",
    "For open-domain question answering we adopt a dual-encoder dense retriever that outperforms BM25 [CIT].",
    "Scientific paper embeddings can be learned from the citation graph as a relatedness signal [CIT].",
    "We follow a two-stage prefetch-and-rerank pipeline with a cross-encoder reranker [CIT].",
    "Word representations are pre-trained with a continuous skip-gram model over a large corpus [CIT].",
]

# Fixed GLOBAL inputs: a citing paper's title + abstract snippet — exercises the
# GLOBAL branch of D1 (recommend papers for a whole query paper).
_GLOBAL_QUERIES: List[Dict[str, str]] = [
    {"citing_title": "A Survey of Pretrained Transformer Language Models",
     "citing_abstract": "We survey pretrained transformer language models for natural language "
                        "understanding, covering masked and autoregressive pretraining objectives, "
                        "transfer learning, and downstream fine-tuning across many tasks."},
    {"citing_title": "Neural Dense Retrieval for Scientific Literature Search",
     "citing_abstract": "We study dense passage retrieval for scientific document search, comparing "
                        "dual-encoder embeddings against BM25 baselines and reranking with a cross-encoder."},
]


def _pct(xs: List[float]) -> Dict[str, float]:
    a = np.asarray(xs, dtype=np.float64)
    if a.size == 0:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}
    return {"p50": round(float(np.percentile(a, 50)), 2), "p95": round(float(np.percentile(a, 95)), 2),
            "p99": round(float(np.percentile(a, 99)), 2), "mean": round(float(a.mean()), 2)}


def _job_latency_ms(job, fallback_ms: float) -> float:
    """Prefer the agent-reported latency; fall back to the wall-clock measurement."""
    try:
        v = job.metrics.get("latency_ms")
        if isinstance(v, (int, float)):
            return float(v)
    except Exception:
        pass
    return float(fallback_ms)


def benchmark(cfg: AppConfig = None, n: int = 30, warmup: int = 3, save: bool = True) -> Dict:
    """Time ``CitationAgent.recommend`` over a fixed LOCAL/GLOBAL workload.

    Builds the agent ONCE (offline, deterministic), runs ``warmup`` discarded
    iterations, then times ``n`` recommendations. Degrades gracefully — any
    failure is logged and returns a stub dict rather than raising.
    """
    cfg = cfg or AppConfig()
    # Force the offline seed corpus + offline citation supervision for determinism.
    cfg.data.use_hf_corpus = False
    cfg.data.use_hf_cite = False

    device = "cpu"
    try:
        import torch  # lazy
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        pass

    try:
        from ..agent.citation_agent import CitationAgent  # lazy (pulls the engine)
        agent = CitationAgent(cfg, load_model=False)
    except Exception as exc:
        logger.warning("benchmark: could not build agent (%s)", exc)
        out = {"device": device, "retriever": "?", "reranker": "?", "n_papers": 0,
               "n": n, "warmup": warmup, "error": str(exc),
               "latency_ms": _pct([]), "throughput_per_s": 0.0,
               "decision_presence": {}, "by_mode": {}, "modes": {}, "statuses": {}}
        if save:
            _save(out)
        return out

    # Build a deterministic workload of (kind, payload) of length n + warmup.
    workload: List[Dict] = []
    locals_ = [{"kind": "local", "context": c} for c in _LOCAL_CONTEXTS]
    globals_ = [{"kind": "global", **g} for g in _GLOBAL_QUERIES]
    pool = []
    for i in range(max(len(locals_), len(globals_))):
        if i < len(locals_):
            pool.append(locals_[i])
        if i < len(globals_):
            pool.append(globals_[i])
    if not pool:
        pool = [{"kind": "local", "context": "We use a transformer encoder [CIT]."}]
    total = n + warmup
    workload = (pool * (total // len(pool) + 1))[:total]

    def _run(item: Dict):
        if item["kind"] == "local":
            return agent.recommend(item["context"], mode="local", save=False)
        return agent.recommend("", citing_title=item.get("citing_title", ""),
                               citing_abstract=item.get("citing_abstract", ""),
                               mode="global", save=False)

    # Warmup (discarded).
    for item in workload[:warmup]:
        try:
            _run(item)
        except Exception as exc:
            logger.info("benchmark warmup failed (%s)", exc)

    lat: List[float] = []
    lat_local: List[float] = []
    lat_global: List[float] = []
    decision_counts: Dict[str, int] = {}
    mode_counts: Dict[str, int] = {}
    status_counts: Dict[str, int] = {}
    n_ok = 0
    for item in workload[warmup:]:
        t0 = time.perf_counter()
        try:
            job = _run(item)
            wall = (time.perf_counter() - t0) * 1000.0
            ms = _job_latency_ms(job, wall)
            lat.append(ms)
            (lat_local if item["kind"] == "local" else lat_global).append(ms)
            n_ok += 1
            try:
                mode_counts[job.mode] = mode_counts.get(job.mode, 0) + 1
                status_counts[job.status.value] = status_counts.get(job.status.value, 0) + 1
                for d in job.decisions:
                    decision_counts[d.id] = decision_counts.get(d.id, 0) + 1
            except Exception:
                pass
        except Exception as exc:
            logger.info("benchmark iteration failed (%s)", exc)

    mean_ms = float(np.mean(lat)) if lat else 0.0
    eng = agent.engine
    decision_presence = {d: round(decision_counts[d] / n_ok, 3) for d in sorted(decision_counts)} if n_ok else {}

    out = {
        "device": device,
        "retriever": getattr(eng.dense, "name", "?"),
        "retriever_version": getattr(eng.dense, "version", "?"),
        "reranker": getattr(eng.reranker, "name", "?"),
        "n_papers": len(eng.papers),
        "n": n_ok, "warmup": warmup,
        "latency_ms": _pct(lat),
        "latency_local_ms": _pct(lat_local),
        "latency_global_ms": _pct(lat_global),
        "throughput_per_s": round(1000.0 / max(1e-6, mean_ms), 2) if lat else 0.0,
        "decision_presence": decision_presence,
        "modes": mode_counts,
        "statuses": status_counts,
    }
    if save:
        _save(out)
    logger.info("benchmark: n=%d p50=%.1fms p95=%.1fms throughput=%.1f/s",
                n_ok, out["latency_ms"]["p50"], out["latency_ms"]["p95"], out["throughput_per_s"])
    return out


def _save(out: Dict) -> None:
    try:
        d = run_dir() / "benchmark"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"benchmark-{utc_stamp()}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        (d / "latest.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.info("benchmark: could not save (%s)", exc)


__all__ = ["benchmark"]
