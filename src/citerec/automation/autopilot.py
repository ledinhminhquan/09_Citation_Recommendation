"""One-button autopilot: data → train → eval → analysis → report + slides + grade + bundle.

Each stage is isolated in try/except and never aborts; always returns a per-stage
summary and writes a submission bundle to ``artifacts/submission/submission-<stamp>/``.
Heavy/optional stages (training, which needs torch + datasets) degrade gracefully:
when unavailable the system evaluates the zero-shot / TF-IDF fallback instead.
"""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..config import AppConfig, artifacts_dir, ensure_dirs
from ..logging_utils import get_logger, utc_now_iso, utc_stamp

logger = get_logger(__name__)


def _step(steps: List[Dict], name: str, fn: Callable[[], Any], skip: bool = False) -> Optional[Any]:
    if skip:
        steps.append({"step": name, "status": "skipped", "seconds": 0.0})
        return None
    t0 = time.perf_counter()
    try:
        out = fn()
        steps.append({"step": name, "status": "ok", "seconds": round(time.perf_counter() - t0, 2)})
        return out
    except Exception as exc:
        logger.warning("autopilot step %s failed: %s", name, exc)
        steps.append({"step": name, "status": "error", "error": str(exc),
                      "seconds": round(time.perf_counter() - t0, 2)})
        return None


def _demo_agent(cfg: AppConfig) -> Dict:
    from ..agent.citation_agent import CitationAgent
    agent = CitationAgent(cfg, load_model=False)
    out = []
    for d in [{"context": "We retrieve passages with a dual-encoder dense retriever that beats BM25 [CITATION]."},
              {"citing_title": "Citation-informed scientific paper embeddings",
               "citing_abstract": "We learn document embeddings from the citation graph.", "mode": "global"}]:
        job = agent.recommend(d.get("context", ""), citing_title=d.get("title", d.get("citing_title", "")),
                              citing_abstract=d.get("citing_abstract", ""), mode=d.get("mode", "auto"), save=False)
        sd = job.to_dict()
        out.append({"mode": sd["mode"], "status": sd["status"],
                    "decisions": [(x["id"], x["branch"]) for x in sd["decisions"]],
                    "top": [r["title"][:60] for r in sd["recommendations"][:3]]})
    return {"demos": out}


def run_autopilot(cfg: AppConfig, title: str = None, author: str = None,
                  train: bool = True, limit: Optional[int] = None) -> Dict:
    ensure_dirs()
    title = title or cfg.project_title
    author = author or cfg.author
    steps: List[Dict] = []

    _step(steps, "prepare_data", lambda: __import__(
        "citerec.data.download_dataset", fromlist=["download_all"]).download_all(cfg))
    if train:
        _step(steps, "train_retriever", lambda: __import__(
            "citerec.training.train_retriever", fromlist=["train_retriever"]).train_retriever(cfg, limit=limit))
        _step(steps, "train_reranker", lambda: __import__(
            "citerec.training.train_reranker", fromlist=["train_reranker"]).train_reranker(cfg, limit=limit))
    _step(steps, "evaluate", lambda: __import__(
        "citerec.training.evaluate", fromlist=["evaluate"]).evaluate(cfg))
    _step(steps, "benchmark", lambda: __import__(
        "citerec.analysis.latency", fromlist=["benchmark"]).benchmark(cfg, n=16, warmup=2))
    _step(steps, "error_analysis", lambda: __import__(
        "citerec.analysis.error_analysis", fromlist=["error_analysis"]).error_analysis(cfg))
    _step(steps, "demo_agent", lambda: _demo_agent(cfg))
    _step(steps, "monitoring", lambda: __import__(
        "citerec.monitoring.drift_report", fromlist=["monitoring_report"]).monitoring_report(cfg))

    stamp = utc_stamp()
    sub = artifacts_dir() / "submission" / f"submission-{stamp}"
    sub.mkdir(parents=True, exist_ok=True)
    report = _step(steps, "report", lambda: __import__(
        "citerec.autoreport.report_pdf", fromlist=["generate_report"]).generate_report(
        cfg, title=title, author=author, out_path=sub / "report.pdf"))
    slides = _step(steps, "slides", lambda: __import__(
        "citerec.autoreport.slides_pptx", fromlist=["generate_slides"]).generate_slides(
        cfg, title=title, author=author, out_path=sub / "slides.pptx"))
    checklist = _step(steps, "grading", lambda: __import__(
        "citerec.grading.checklist", fromlist=["build_checklist"]).build_checklist(
        Path(__file__).resolve().parents[3]))

    manifest = {"generated_at": utc_now_iso(), "title": title, "author": author,
                "student_id": cfg.student_id, "steps": steps, "grading_checklist": checklist}
    (sub / "submission_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                                  encoding="utf-8")
    zip_path = None
    try:
        zip_path = sub / "submission_bundle.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sub.iterdir():
                if f.is_file() and f.name != "submission_bundle.zip":
                    z.write(f, f.name)
    except Exception as exc:
        logger.warning("bundle zip failed: %s", exc)

    logger.info("Autopilot done -> %s", sub)
    return {"submission_dir": str(sub), "steps": steps,
            "grade_summary": (checklist or {}).get("summary"),
            "report": str(report) if report else None, "slides": str(slides) if slides else None,
            "zip": str(zip_path) if zip_path else None}


__all__ = ["run_autopilot"]
