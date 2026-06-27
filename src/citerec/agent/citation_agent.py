"""The citation-recommendation agent — a deterministic FSM that turns a citation
context (or a query paper) into a ranked list of papers to cite.

    understand (D1 mode) -> prefetch + filter (D2) + coverage-gate (D3 widen)
        -> rerank (D4 gate) -> present + abstain (D5) [+ citation sentence (D6)]

Holds a CiteEngine (dense + BM25 + reranker over the candidate corpus). Runs fully
offline (TF-IDF retriever + identity reranker over the seed corpus) and upgrades
when a fine-tuned retriever + a cross-encoder are present. Every step is timed and
traced; same input + same index + brain disabled ⇒ identical output.
"""

from __future__ import annotations

import time
from typing import Any, Callable, List, Optional, Union

from ..config import AppConfig, ensure_dirs
from ..logging_utils import JsonlLogger, get_logger
from ..search.engine import CiteEngine
from . import tools
from .llm_orchestrator import LLMBrain
from .state import JobState, JobStatus, ToolTrace

logger = get_logger(__name__)


class CitationAgent:
    def __init__(self, cfg: Optional[AppConfig] = None, *, load_model: bool = True,
                 engine: Optional[CiteEngine] = None):
        self.cfg = cfg or AppConfig()
        self.engine = engine or CiteEngine.from_config(self.cfg, load_model=load_model)
        self.brain = LLMBrain(self.cfg.agent)
        ensure_dirs()
        self._log = JsonlLogger(self.cfg.serving.query_log_path) if self.cfg.serving.log_queries else None

    def _step(self, job: JobState, name: str, fn: Callable[[], JobState], summary: str = "") -> JobState:
        t0 = time.perf_counter()
        try:
            job = fn()
            ok, err = True, None
        except Exception as exc:
            logger.warning("tool %s failed: %s", name, exc)
            ok, err = False, str(exc)
        job.add_trace(ToolTrace(tool=name, ok=ok, latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                                summary=summary or name, error=err))
        return job

    def recommend(self, context: Union[str, dict] = "", *, citing_title: str = "",
                  citing_abstract: str = "", mode: str = "auto",
                  exclude_ids: Optional[List[str]] = None, top_k: Optional[int] = None,
                  save: bool = True) -> JobState:
        if isinstance(context, dict):
            citing_title = context.get("citing_title", citing_title)
            citing_abstract = context.get("citing_abstract", citing_abstract)
            mode = context.get("mode", mode)
            context = context.get("context", "")
        job = JobState(context=(context or "").strip(), citing_title=citing_title.strip(),
                       citing_abstract=citing_abstract.strip(), requested_mode=mode,
                       exclude_ids=list(exclude_ids or []))
        if top_k:
            self.cfg.search.final_k = max(1, min(int(top_k), 50))
        if not (job.context or job.citing_title or job.citing_abstract):
            job.status = JobStatus.FAILED
            return job
        t0 = time.perf_counter()
        job = self._step(job, "understand", lambda: tools.tool_understand(job, self.cfg, brain=self.brain),
                         summary="parse + mode routing (D1)")
        job = self._step(job, "prefetch", lambda: tools.tool_prefetch(job, self.cfg, engine=self.engine),
                         summary="prefetch + filter + coverage (D2,D3)")
        job = self._step(job, "rerank", lambda: tools.tool_rerank(job, self.cfg, engine=self.engine),
                         summary="rerank gate (D4)")
        job = self._step(job, "present", lambda: tools.tool_present(job, self.cfg, engine=self.engine, brain=self.brain),
                         summary="abstain + present (D5,D6)")
        job.metrics["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        if job.recommendations:
            job.status = JobStatus.COMPLETED
        elif any(d.id == "D5" and d.branch == "abstain" for d in job.decisions):
            job.status = JobStatus.ABSTAINED
        else:
            job.status = JobStatus.NO_RESULTS
        if save and self._log is not None:
            try:
                self._log.log("recommend", mode=job.mode, status=job.status.value,
                              n=len(job.recommendations), metrics=job.metrics)
            except Exception:
                pass
        return job

    # convenience: GLOBAL "more like this paper" for an existing corpus id
    def related(self, paper_id: str, k: Optional[int] = None) -> List[dict]:
        ids = self.engine.related(paper_id, k or self.cfg.search.related_k)
        return self.engine.meta(ids)


_AGENT: Optional[CitationAgent] = None


def get_agent(cfg: Optional[AppConfig] = None, **kwargs) -> CitationAgent:
    global _AGENT
    if _AGENT is None:
        _AGENT = CitationAgent(cfg, **kwargs)
    return _AGENT


__all__ = ["CitationAgent", "get_agent"]
