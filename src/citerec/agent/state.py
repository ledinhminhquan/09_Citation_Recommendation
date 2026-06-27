"""Shared state types for the citation-recommendation agent.

The agent is a deterministic finite-state machine; ``JobState`` is its context
object, carrying the parsed citation context, the detected mode, the prefetched
and reranked candidates, the ranked recommendations, and a full audit trail
(``Decision`` records for D1–D5 + ``ToolTrace`` per tool call).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class JobStatus(str, Enum):
    PENDING = "pending"
    PARSED = "parsed"
    PREFETCHED = "prefetched"
    COMPLETED = "completed"
    NO_RESULTS = "no_results"
    ABSTAINED = "abstained"     # D5 abstain gate fired: no sufficiently relevant citation found
    FAILED = "failed"


@dataclass
class ToolTrace:
    tool: str
    ok: bool
    latency_ms: float
    summary: str = ""
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"tool": self.tool, "ok": self.ok, "latency_ms": self.latency_ms,
                "summary": self.summary, "error": self.error}


@dataclass
class Decision:
    id: str               # D1..D5
    name: str
    branch: str
    score: Optional[float] = None
    detail: str = ""
    llm_used: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "name": self.name, "branch": self.branch,
                "score": self.score, "detail": self.detail, "llm_used": self.llm_used}


@dataclass
class JobState:
    # ---- inputs --------------------------------------------------------------
    context: str = ""                  # citation context: the manuscript sentence/passage needing a citation
    citing_title: str = ""             # optional metadata of the citing (query) paper
    citing_abstract: str = ""
    requested_mode: str = "auto"       # auto | local | global
    # ---- derived -------------------------------------------------------------
    status: JobStatus = JobStatus.PENDING
    mode: str = "local"                # resolved mode after D1
    query_text: str = ""               # the text actually embedded/searched (context [+ citing meta])
    expanded_query: str = ""
    exclude_ids: List[str] = field(default_factory=list)   # self-cites / already-cited to filter (D3)
    n_candidates: int = 0
    # ---- outputs -------------------------------------------------------------
    recommendations: List[Dict[str, Any]] = field(default_factory=list)  # ranked papers + reason
    decisions: List[Decision] = field(default_factory=list)
    trace: List[ToolTrace] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    model_versions: Dict[str, str] = field(default_factory=dict)
    # ---- internal (not serialized) ------------------------------------------
    _parsed: Dict[str, Any] = field(default_factory=dict, repr=False)  # parsed context fields
    _candidates: List[Any] = field(default_factory=list, repr=False)   # [(id, score)]
    _reranked: bool = field(default=False, repr=False)

    def add_trace(self, t: ToolTrace) -> None:
        self.trace.append(t)

    def add_decision(self, d: Decision) -> None:
        self.decisions.append(d)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "context": self.context, "citing_title": self.citing_title,
            "requested_mode": self.requested_mode, "mode": self.mode,
            "status": self.status.value, "query_text": self.query_text,
            "expanded_query": self.expanded_query, "exclude_ids": self.exclude_ids,
            "n_candidates": self.n_candidates, "n_recommendations": len(self.recommendations),
            "recommendations": self.recommendations, "reranked": self._reranked,
            "decisions": [d.to_dict() for d in self.decisions],
            "trace": [t.to_dict() for t in self.trace],
            "metrics": self.metrics, "model_versions": self.model_versions,
        }


__all__ = ["JobStatus", "ToolTrace", "Decision", "JobState"]
