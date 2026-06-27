"""Command-line interface — the single entrypoint for the Citation Recommendation
system.

    citerec <command> [options]

Commands: data, pairs, train-retriever, train-reranker, tune, evaluate, recommend,
related, demo-agent, serve, benchmark, error-analysis, monitor, generate-report,
generate-slides, autopilot, grade.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from .config import AppConfig, ensure_dirs, load_config
from .logging_utils import get_logger

logger = get_logger(__name__)

TITLE = "Citation Recommendation System"
AUTHOR = "Le Dinh Minh Quan"


def _load(args) -> AppConfig:
    cfg = load_config(args.config) if getattr(args, "config", None) else AppConfig()
    ensure_dirs()
    return cfg


def cmd_data(args):
    from .data.download_dataset import download_all
    cfg = _load(args)
    if getattr(args, "corpus_limit", None):
        cfg.data.corpus_limit = args.corpus_limit
    print(json.dumps(download_all(cfg), indent=2, ensure_ascii=False))


def cmd_pairs(args):
    from .data.citation_pairs import build_training_data
    data = build_training_data(_load(args), limit=args.limit)
    ex = data["train_triplets"][:3]
    print(json.dumps({"source": data["source"], "n_train": data["n_train"],
                      "n_eval": data["n_eval"], "n_corpus": data["n_corpus"],
                      "examples": [{"anchor": a[:120], "positive": p[:120], "negative": (n or "")[:80]}
                                   for a, p, n in ex]}, indent=2, ensure_ascii=False))


def cmd_train_retriever(args):
    from .training.train_retriever import train_retriever
    print(json.dumps(train_retriever(_load(args), limit=args.limit, base_model=args.base_model), indent=2))


def cmd_train_reranker(args):
    from .training.train_reranker import train_reranker
    print(json.dumps(train_reranker(_load(args), limit=args.limit, base_model=args.base_model), indent=2))


def cmd_tune(args):
    from .training.tune import tune_retriever
    print(json.dumps(tune_retriever(_load(args), n_trials=args.n_trials, limit=args.limit), indent=2))


def cmd_evaluate(args):
    from .training.evaluate import evaluate
    print(json.dumps(evaluate(_load(args), limit=args.limit).get("summary", {}), indent=2, ensure_ascii=False))


def cmd_recommend(args):
    from .agent.citation_agent import CitationAgent
    agent = CitationAgent(_load(args), load_model=not args.tfidf)
    job = agent.recommend(args.context or "", citing_title=args.title or "",
                          citing_abstract=args.abstract or "", mode=args.mode,
                          top_k=args.top_k, save=False)
    print(json.dumps(job.to_dict(), indent=2, ensure_ascii=False))


def cmd_related(args):
    from .agent.citation_agent import CitationAgent
    agent = CitationAgent(_load(args), load_model=not args.tfidf)
    print(json.dumps({"paper_id": args.paper_id,
                      "related": agent.related(args.paper_id, args.top_k)}, indent=2, ensure_ascii=False))


def cmd_demo_agent(args):
    from .agent.citation_agent import CitationAgent
    agent = CitationAgent(_load(args), load_model=not args.tfidf)
    demos = [
        {"context": "Our encoder is built solely on self-attention, dispensing with recurrence [CITATION]."},
        {"context": "We retrieve passages with a dual-encoder dense retriever that outperforms BM25 [CITATION].",
         "title": "Efficient retrieval-augmented QA"},
        {"title": "Citation-informed scientific paper embeddings",
         "abstract": "We learn document embeddings from the citation graph for scientific papers, "
                     "useful for recommendation and classification.", "mode": "global"},
    ]
    for d in demos:
        job = agent.recommend(d.get("context", ""), citing_title=d.get("title", ""),
                              citing_abstract=d.get("abstract", ""), mode=d.get("mode", "auto"), save=False)
        sd = job.to_dict()
        print(f"\nQUERY mode={sd['mode']} status={sd['status']}")
        print(f"  decisions={[(x['id'], x['branch']) for x in sd['decisions']]}")
        for r in sd["recommendations"][:3]:
            print(f"    [{r['score']:.3f}] {r['title'][:64]}")


def cmd_serve(args):
    import os
    import uvicorn
    if args.config:
        os.environ["CITEREC_INFER_CONFIG"] = str(args.config)
    target = "citerec.api.app_combined:app" if args.ui else "citerec.api.main:app"
    uvicorn.run(target, host=args.host, port=args.port, reload=False)


def cmd_benchmark(args):
    from .analysis.latency import benchmark
    print(json.dumps(benchmark(_load(args), n=args.n, warmup=args.warmup), indent=2))


def cmd_error_analysis(args):
    from .analysis.error_analysis import error_analysis
    print(json.dumps(error_analysis(_load(args), limit=args.limit), indent=2, ensure_ascii=False))


def cmd_monitor(args):
    from .monitoring.drift_report import monitoring_report
    print(json.dumps(monitoring_report(_load(args), log_path=args.log), indent=2))


def cmd_generate_report(args):
    from .autoreport.report_pdf import generate_report
    print("Report ->", generate_report(_load(args), title=args.title, author=args.author))


def cmd_generate_slides(args):
    from .autoreport.slides_pptx import generate_slides
    print("Slides ->", generate_slides(_load(args), title=args.title, author=args.author))


def cmd_autopilot(args):
    from .automation.autopilot import run_autopilot
    print(json.dumps(run_autopilot(_load(args), title=args.title, author=args.author,
                                   train=not args.no_train, limit=args.limit), indent=2))


def cmd_grade(args):
    from .grading.checklist import build_checklist
    repo = Path(args.repo) if args.repo else Path(__file__).resolve().parents[2]
    print(json.dumps(build_checklist(repo), indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="citerec", description=TITLE)
    p.add_argument("--config", help="Path to a YAML config")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("data", help="prefetch/sanity-check corpus + citation + eval datasets")
    sp.add_argument("--corpus-limit", type=int, default=None); sp.set_defaults(func=cmd_data)
    sp = sub.add_parser("pairs", help="show generated (context->cited) training triplets")
    sp.add_argument("--limit", type=int, default=None); sp.set_defaults(func=cmd_pairs)
    sp = sub.add_parser("train-retriever", help="fine-tune the context->cited bi-encoder (MNRL)")
    sp.add_argument("--limit", type=int, default=None); sp.add_argument("--base-model", default=None)
    sp.set_defaults(func=cmd_train_retriever)
    sp = sub.add_parser("train-reranker", help="fine-tune the cross-encoder reranker (BCE)")
    sp.add_argument("--limit", type=int, default=None); sp.add_argument("--base-model", default=None)
    sp.set_defaults(func=cmd_train_reranker)
    sp = sub.add_parser("tune", help="basic LR hyperparameter search")
    sp.add_argument("--n-trials", type=int, default=3); sp.add_argument("--limit", type=int, default=8000)
    sp.set_defaults(func=cmd_tune)
    sp = sub.add_parser("evaluate", help="retriever vs BM25/zero-shot (Recall/MRR/MAP/nDCG)")
    sp.add_argument("--limit", type=int, default=None); sp.set_defaults(func=cmd_evaluate)
    sp = sub.add_parser("recommend", help="recommend citations for a context or a paper")
    sp.add_argument("--context", default=""); sp.add_argument("--title", default="")
    sp.add_argument("--abstract", default=""); sp.add_argument("--mode", default="auto")
    sp.add_argument("--top-k", type=int, default=10); sp.add_argument("--tfidf", action="store_true")
    sp.set_defaults(func=cmd_recommend)
    sp = sub.add_parser("related", help="more-like-this neighbours of a corpus paper id")
    sp.add_argument("paper_id"); sp.add_argument("--top-k", type=int, default=10)
    sp.add_argument("--tfidf", action="store_true"); sp.set_defaults(func=cmd_related)
    sp = sub.add_parser("demo-agent", help="run the agent on sample citation queries")
    sp.add_argument("--tfidf", action="store_true"); sp.set_defaults(func=cmd_demo_agent)
    sp = sub.add_parser("serve", help="start the FastAPI server")
    sp.add_argument("--host", default="0.0.0.0"); sp.add_argument("--port", type=int, default=8000)
    sp.add_argument("--ui", action="store_true"); sp.set_defaults(func=cmd_serve)
    sp = sub.add_parser("benchmark", help="latency benchmark")
    sp.add_argument("--n", type=int, default=30); sp.add_argument("--warmup", type=int, default=3)
    sp.set_defaults(func=cmd_benchmark)
    sp = sub.add_parser("error-analysis", help="per-query wins/losses vs BM25")
    sp.add_argument("--limit", type=int, default=None); sp.set_defaults(func=cmd_error_analysis)
    sp = sub.add_parser("monitor", help="monitoring report from query logs")
    sp.add_argument("--log", default=None); sp.set_defaults(func=cmd_monitor)
    sp = sub.add_parser("generate-report", help="generate the PDF report")
    sp.add_argument("--title", default=TITLE); sp.add_argument("--author", default=AUTHOR)
    sp.set_defaults(func=cmd_generate_report)
    sp = sub.add_parser("generate-slides", help="generate the PPTX slides")
    sp.add_argument("--title", default=TITLE); sp.add_argument("--author", default=AUTHOR)
    sp.set_defaults(func=cmd_generate_slides)
    sp = sub.add_parser("autopilot", help="one-button: train -> eval -> analysis -> report+slides")
    sp.add_argument("--title", default=TITLE); sp.add_argument("--author", default=AUTHOR)
    sp.add_argument("--no-train", action="store_true"); sp.add_argument("--limit", type=int, default=None)
    sp.set_defaults(func=cmd_autopilot)
    sp = sub.add_parser("grade", help="rubric completeness self-check")
    sp.add_argument("--repo", default=None); sp.set_defaults(func=cmd_grade)
    return p


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
