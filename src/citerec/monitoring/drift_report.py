"""Production monitoring & input-drift report from the query log (JSONL).

Reads the append-only query log written by the serving agent
(:class:`citerec.logging_utils.JsonlLogger` at ``cfg.serving.query_log_path``)
and turns raw ``recommend`` events into an at-a-glance health picture:
request volume, mode distribution (LOCAL vs GLOBAL), abstain / no-result rates,
latency (mean + p95), optional LLM brain-fallback usage, and a simple
*input-drift* signal that compares a recent window of traffic against an earlier
baseline window (a rising abstain / no-result rate or a shifting mode mix is the
tell-tale of a corpus or query-distribution shift).

Each logged event has the shape::

    {"ts": ..., "event": "recommend", "mode": "local"|"global",
     "status": "completed"|"no_results"|"abstained"|"failed",
     "n": <int recommendations>, "metrics": {"latency_ms": ..., ...}}

The function never raises past its entrypoint: a missing/empty/corrupt log
yields ``{"status": "no_data", ...}`` so callers (CLI, autoreport, API) can rely
on a dict always coming back. Heavy deps are avoided entirely; only the stdlib
is used so the module imports cleanly offline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger, utc_stamp

logger = get_logger(__name__)

# event field this monitor cares about
_RECOMMEND = "recommend"
# statuses that mean "served a useful answer" vs the failure / decline modes
_ABSTAINED = "abstained"
_NO_RESULTS = "no_results"
_FAILED = "failed"
_VALID_MODES = ("local", "global")


def _read_logs(path: Path) -> List[Dict[str, Any]]:
    """Load and parse the JSONL query log, skipping blank/corrupt lines."""
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    try:
        raw = path.read_text(encoding="utf-8")
    except Exception as exc:  # unreadable file => behave like "no data"
        logger.warning("could not read query log %s: %s", path, exc)
        return rows
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _percentile(values: List[float], pct: float) -> Optional[float]:
    """Nearest-rank percentile (stdlib only). ``pct`` in [0, 100]."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(float(ordered[0]), 1)
    rank = max(0, min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(float(ordered[rank]), 1)


def _safe_mean(values: List[float]) -> Optional[float]:
    return round(sum(values) / len(values), 1) if values else None


def _window_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate one window of ``recommend`` events into monitoring metrics."""
    n = len(rows)
    if n == 0:
        return {"n": 0}

    modes: Dict[str, int] = {}
    statuses: Dict[str, int] = {}
    lats: List[float] = []
    n_recs: List[float] = []
    ctx_lens: List[float] = []
    abstained = no_results = failed = 0
    brain_calls = brain_used = 0

    for r in rows:
        mode = str(r.get("mode", "?")).lower()
        modes[mode] = modes.get(mode, 0) + 1

        status = str(r.get("status", "?"))
        statuses[status] = statuses.get(status, 0) + 1
        if status == _ABSTAINED:
            abstained += 1
        elif status == _NO_RESULTS:
            no_results += 1
        elif status == _FAILED:
            failed += 1

        # n recommendations served (also a "zero result" backstop signal)
        n_val = r.get("n")
        if isinstance(n_val, (int, float)):
            n_recs.append(float(n_val))

        metrics = r.get("metrics") or {}
        if isinstance(metrics, dict):
            lat = metrics.get("latency_ms")
            if isinstance(lat, (int, float)):
                lats.append(float(lat))
            # input-drift proxy: context length if the serving layer recorded it
            for key in ("context_len", "context_chars", "query_len"):
                cl = metrics.get(key)
                if isinstance(cl, (int, float)):
                    ctx_lens.append(float(cl))
                    break
            # optional LLM brain-fallback accounting (only if surfaced in metrics)
            if "llm_used" in metrics or "brain_used" in metrics:
                brain_calls += 1
                if metrics.get("llm_used") or metrics.get("brain_used"):
                    brain_used += 1

    def _rate(count: int) -> float:
        return round(count / n, 4)

    mode_dist = {m: round(c / n, 4) for m, c in modes.items()}

    stats: Dict[str, Any] = {
        "n": n,
        "modes": modes,
        "mode_distribution": mode_dist,
        "local_rate": mode_dist.get("local", 0.0),
        "global_rate": mode_dist.get("global", 0.0),
        "statuses": statuses,
        "abstain_rate": _rate(abstained),
        "no_results_rate": _rate(no_results),
        "failure_rate": _rate(failed),
        "completed_rate": _rate(statuses.get("completed", 0)),
        "mean_latency_ms": _safe_mean(lats),
        "p95_latency_ms": _percentile(lats, 95),
        "mean_n_recommendations": _safe_mean(n_recs),
    }
    # only emit the context-length drift proxy when it is actually present
    if ctx_lens:
        stats["mean_context_len"] = _safe_mean(ctx_lens)
    # only emit brain-fallback figures when the serving layer surfaced them
    if brain_calls:
        stats["brain_fallback_rate"] = round(brain_used / brain_calls, 4)
        stats["brain_fallback_calls"] = brain_used
    return stats


def _delta(base: Dict[str, Any], recent: Dict[str, Any], key: str) -> Optional[float]:
    a, b = base.get(key), recent.get(key)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return round(float(b) - float(a), 4)
    return None


def _drift(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compare an earlier baseline window with the recent window for drift."""
    if len(rows) < 6:
        return {
            "available": False,
            "reason": "need >=6 events to split baseline/recent windows",
        }
    half = len(rows) // 2
    base = _window_stats(rows[:half])
    recent = _window_stats(rows[half:])

    d_abstain = _delta(base, recent, "abstain_rate")
    d_no_results = _delta(base, recent, "no_results_rate")
    d_local = _delta(base, recent, "local_rate")
    d_latency = _delta(base, recent, "mean_latency_ms")
    d_ctx = _delta(base, recent, "mean_context_len")

    flags: List[str] = []
    if (d_abstain or 0) > 0.10:
        flags.append("rising_abstain_rate")
    if (d_no_results or 0) > 0.10:
        flags.append("rising_no_results_rate")
    if d_local is not None and abs(d_local) > 0.20:
        flags.append("mode_mix_shift")
    if d_latency is not None and base.get("mean_latency_ms"):
        base_lat = base["mean_latency_ms"] or 1.0
        if d_latency / base_lat > 0.50:  # latency up >50% vs baseline
            flags.append("latency_regression")
    if d_ctx is not None and base.get("mean_context_len"):
        base_ctx = base["mean_context_len"] or 1.0
        if abs(d_ctx) / base_ctx > 0.30:  # input length shifted >30%
            flags.append("input_length_shift")

    return {
        "available": True,
        "baseline_window": base,
        "recent_window": recent,
        "delta_abstain_rate": d_abstain,
        "delta_no_results_rate": d_no_results,
        "delta_local_rate": d_local,
        "delta_mean_latency_ms": d_latency,
        "delta_mean_context_len": d_ctx,
        "flags": flags,
        "alert": bool(flags),
    }


def _recommendations(overall: Dict[str, Any], drift: Dict[str, Any]) -> List[str]:
    """Turn the computed metrics into plain-English operator guidance."""
    recs: List[str] = []
    abstain = overall.get("abstain_rate") or 0.0
    no_results = overall.get("no_results_rate") or 0.0
    failure = overall.get("failure_rate") or 0.0
    p95 = overall.get("p95_latency_ms")

    if abstain > 0.30:
        recs.append(
            "High abstain rate ({:.0%}): consider lowering agent.abstain_local/"
            "abstain_global or expanding the candidate corpus.".format(abstain))
    if no_results > 0.20:
        recs.append(
            "Elevated no-results rate ({:.0%}): widen prefetch_k or check corpus "
            "coverage for the incoming query distribution.".format(no_results))
    if failure > 0.05:
        recs.append(
            "Non-trivial failure rate ({:.0%}): inspect query-log 'failed' events "
            "and the agent trace for errors.".format(failure))
    if isinstance(p95, (int, float)) and p95 > 1500:
        recs.append(
            "p95 latency is {:.0f} ms: profile prefetch/rerank; consider lowering "
            "reranker.top_k_rerank or disabling rerank for easy queries.".format(p95))
    if drift.get("alert"):
        recs.append(
            "Input-drift flags {}: re-evaluate retriever vs BM25 on a fresh slice "
            "and consider refreshing the index / retraining.".format(drift.get("flags")))
    if not recs:
        recs.append("No action needed: metrics within healthy operating ranges.")
    return recs


def monitoring_report(cfg: AppConfig, log_path: Optional[str] = None, save: bool = True) -> Dict[str, Any]:
    """Compute a production monitoring + input-drift report from the query log.

    Parameters
    ----------
    cfg : AppConfig
        Provides ``cfg.serving.query_log_path`` (the JSONL written at serve time).
    log_path : str, optional
        Override the log location (useful for tests / ad-hoc analysis).
    save : bool
        When ``True`` (default) writes ``run_dir()/monitoring/{latest,monitor-<stamp>}.json``.

    Returns
    -------
    dict
        ``{"status": "no_data"|"ok", "log_path", "n_events", "overall", "drift",
           "recommendations", ...}``. Degrades gracefully — a missing/empty log
        returns ``status == "no_data"`` rather than raising.
    """
    path = Path(log_path) if log_path else cfg.serving.query_log_path
    rows = _read_logs(path)
    # only aggregate genuine recommend events (ignore any other event types)
    recs = [r for r in rows if r.get("event", _RECOMMEND) == _RECOMMEND]

    if not recs:
        logger.info("monitoring: no query events at %s", path)
        result = {
            "status": "no_data",
            "log_path": str(path),
            "n_events": 0,
            "overall": {"n": 0},
            "drift": {"available": False, "reason": "no events"},
            "recommendations": ["No query logs yet: exercise /recommend to populate the log."],
            "note": "no query logs found yet",
            "generated_at": utc_stamp(),
        }
    else:
        overall = _window_stats(recs)
        drift = _drift(recs)
        result = {
            "status": "ok",
            "log_path": str(path),
            "n_events": len(recs),
            "request_volume": len(recs),
            "overall": overall,
            "drift": drift,
            "recommendations": _recommendations(overall, drift),
            "note": "",
            "generated_at": utc_stamp(),
        }

    if save:
        try:
            out = run_dir() / "monitoring"
            out.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(result, indent=2, ensure_ascii=False)
            (out / f"monitor-{utc_stamp()}.json").write_text(payload, encoding="utf-8")
            (out / "latest.json").write_text(payload, encoding="utf-8")
        except Exception as exc:  # persistence is best-effort, never fatal
            logger.warning("monitoring: could not save report: %s", exc)

    logger.info(
        "monitoring: %s events, abstain=%.0f%% no_results=%.0f%% p95=%s ms, drift_alert=%s",
        result["n_events"],
        100 * (result["overall"].get("abstain_rate") or 0.0),
        100 * (result["overall"].get("no_results_rate") or 0.0),
        result["overall"].get("p95_latency_ms"),
        result.get("drift", {}).get("alert", False),
    )
    return result


__all__ = ["monitoring_report"]
