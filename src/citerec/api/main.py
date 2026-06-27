"""FastAPI service for the Citation Recommendation system.

Endpoints
---------
* ``GET  /healthz`` / ``GET /readyz`` / ``GET /version``
* ``POST /recommend``      – citation context (or query paper) -> papers to cite
* ``GET  /related/{id}``   – "more like this" neighbours of a corpus paper
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from .. import __version__
from ..logging_utils import get_logger
from .dependencies import get_agent, get_config
from .schemas import HealthResponse, Recommendation, RecommendRequest, RecommendResponse

logger = get_logger(__name__)
cfg = get_config()
app = FastAPI(title=cfg.serving.api_title, version=cfg.serving.api_version)


@app.get("/healthz", response_model=HealthResponse)
def healthz() -> HealthResponse:
    agent = get_agent()
    return HealthResponse(status="ok", retriever=getattr(agent.engine.dense, "name", "?"),
                          reranker=getattr(agent.engine.reranker, "name", "?"),
                          n_papers=len(agent.engine.papers), version=__version__)


@app.get("/readyz")
def readyz() -> dict:
    get_agent()
    return {"status": "ready"}


@app.get("/version")
def version() -> dict:
    agent = get_agent()
    return {"app": __version__,
            "retriever": getattr(agent.engine.dense, "version", "?"),
            "reranker": getattr(agent.engine.reranker, "version", getattr(agent.engine.reranker, "name", "?")),
            "model_version": cfg.serving.model_version}


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest) -> RecommendResponse:
    if not (req.context.strip() or req.citing_title.strip() or req.citing_abstract.strip()):
        raise HTTPException(status_code=422, detail="provide a context or a citing title/abstract")
    agent = get_agent()
    job = agent.recommend(req.context, citing_title=req.citing_title, citing_abstract=req.citing_abstract,
                          mode=req.mode, exclude_ids=req.exclude_ids, top_k=req.top_k, save=True)
    sd = job.to_dict()
    return RecommendResponse(
        mode=sd["mode"], status=sd["status"], n_recommendations=sd["n_recommendations"],
        recommendations=[Recommendation(**r) for r in sd["recommendations"]],
        citation_sentence=sd["metrics"].get("citation_sentence"),
        decisions=sd["decisions"], trace=sd["trace"], metrics=sd["metrics"],
        model_versions=sd["model_versions"])


@app.get("/related/{paper_id}")
def related(paper_id: str, k: int = 10) -> dict:
    agent = get_agent()
    papers = agent.related(paper_id, k)
    if not papers and paper_id not in agent.engine.papers:
        raise HTTPException(status_code=404, detail=f"unknown paper_id: {paper_id}")
    return {"paper_id": paper_id, "related": papers}


__all__ = ["app"]
