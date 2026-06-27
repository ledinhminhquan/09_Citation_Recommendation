"""Pydantic request/response schemas for the Citation Recommendation API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class RecommendOptions(BaseModel):
    rerank: bool = Field(True, description="Allow the gated cross-encoder reranker")
    use_brain: bool = Field(False, description="Use the optional LLM brain (off w/o key)")
    exclude_self: bool = Field(True, description="Drop the citing paper / self-citations")
    top_k: int = Field(10, description="Number of recommendations to return")


class RecommendRequest(BaseModel):
    context: str = Field("", description="Citation context: the manuscript sentence/passage "
                                         "where a citation belongs (mark the slot with [CITATION])")
    citing_title: str = Field("", description="Optional: the citing paper's title")
    citing_abstract: str = Field("", description="Optional: the citing paper's abstract")
    mode: str = Field("auto", description="local | global | auto")
    exclude_ids: List[str] = Field(default_factory=list, description="Already-cited paper ids to exclude")
    top_k: int = Field(10, description="Number of recommendations to return")


class Recommendation(BaseModel):
    paper_id: str
    rank: int
    score: float
    reranked: bool
    title: str
    authors: str = ""
    year: Optional[int] = None
    categories: List[str] = []
    abstract: str = ""
    reason: str = ""


class RecommendResponse(BaseModel):
    mode: str
    status: str
    n_recommendations: int
    recommendations: List[Recommendation]
    citation_sentence: Optional[str] = None
    decisions: List[Dict[str, Any]]
    trace: List[Dict[str, Any]]
    metrics: Dict[str, Any]
    model_versions: Dict[str, str]


class HealthResponse(BaseModel):
    status: str
    retriever: str
    reranker: str
    n_papers: int
    version: str


__all__ = ["RecommendOptions", "RecommendRequest", "Recommendation", "RecommendResponse",
           "HealthResponse"]
