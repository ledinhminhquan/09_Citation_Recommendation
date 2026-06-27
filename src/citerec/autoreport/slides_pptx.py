"""Generate the submission slides.pptx (python-pptx) — ~12 concise visual slides
matching the assignment's required slide list. Degrades to a Markdown outline if
python-pptx is unavailable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..config import AppConfig, artifacts_dir, run_dir
from ..logging_utils import get_logger
from . import charts as charts_mod
from .artifact_loader import eval_metric, global_metric, load_artifacts, model_version

logger = get_logger(__name__)


def _slides(cfg: AppConfig, arts: Dict[str, Any]) -> List[Tuple[str, List[str]]]:
    mr = eval_metric(arts, "model", "recall@10")
    br = eval_metric(arts, "bm25", "recall@10")
    mm = eval_metric(arts, "model", "mrr@10")
    res = (f"retriever Recall@10 {mr:.3f} vs BM25 {br:.3f}; MRR@10 {mm:.3f}"
           if (mr is not None and br is not None) else "train + evaluate to populate results")
    gr = global_metric(arts, "model", "recall@50")
    glob = f"GLOBAL Recall@50 {gr:.3f} (multi-relevant reference set)" if gr is not None else \
        "GLOBAL mode recommends the whole reference set (multi-relevant)"
    return [
        ("Citation Recommendation System",
         [f"{cfg.author} — Student {cfg.student_id}", "NLP in Industry — Final Assignment",
          "Recommend the papers a manuscript should cite", "Two-stage prefetch → rerank + an agentic FSM"]),
        ("Business Problem & Motivation",
         ["Authors miss relevant prior work; reviewers check completeness",
          "Keyword search misses paraphrased / conceptual citations",
          "The paper firehose makes manual citing slow and incomplete",
          "Goal: suggest the right citation for a claim, with semantic recall"]),
        ("Proposed NLP Solution",
         ["Trainable core: a context→cited-paper bi-encoder (the citation edge is the label)",
          "Prefetch: dense (bge-small) ∥ BM25 → RRF fusion",
          "Rerank: gated cross-encoder over the top-K (SciLit Prefetch+Rerank)",
          "Two modes: LOCAL (sentence→paper) and GLOBAL (paper→reference set)"]),
        ("System Architecture",
         ["parse context → detect mode (LOCAL/GLOBAL)",
          "→ prefetch (dense + BM25 → RRF) → filter self-cites/dups",
          "→ coverage-gate (widen) → gated cross-encoder rerank",
          "→ abstain gate → ranked recommendations (+ citation sentence)"]),
        ("Data Overview",
         ["Corpus: gfissore/arxiv-abstracts-2021 (CC0, ~2M papers)",
          "Citation supervision: allenai/scirepeval cite_prediction (real edges)",
          "Held-out eval: BeIR/scidocs (CC-BY-SA); offline seed of 46 papers + citation graph",
          "Hard negatives = prefetch top-K minus the gold cited paper"]),
        ("Model & Evaluation Results",
         [res, glob, "Metrics: Recall@K (headline), MRR, MAP@K, nDCG@K",
          "Baselines: BM25, zero-shot SPECTER2/SciNCL/bge, prefetch-only vs +rerank"]),
        ("Agentic AI Component",
         ["Deterministic FSM + optional LLM brain (validated, rule fallback)",
          "D1 mode routing · D2 self-citation/duplicate filter",
          "D3 prefetch-coverage gate (widen) · D4 rerank gate",
          "D5 confidence/abstain gate — never force a weak citation"]),
        ("Deployment Overview",
         ["FastAPI /recommend + /related · Gradio UI · CLI `citerec`",
          "Docker + docker-compose · HF Space (Docker SDK)",
          "FAISS prefetch hot path (~tens of ms); gated reranker",
          "index_version + model_version pinned; blue/green re-embed"]),
        ("Ethics, Privacy & Risks",
         ["Popularity / Matthew-effect bias → report tail coverage, debiasing",
          "Self-citation gaming → exclude_self on by default",
          "Privacy: unpublished context → LLM brain opt-in, OFF by default (local core)",
          "Missing-citation false confidence → the abstain gate; suggestions ≠ auto-insert"]),
        ("Key Takeaways & Future Work",
         ["Real citation-edge supervision beats zero-shot scientific encoders",
          "Prefetch→rerank gives strong recall at low rerank cost (SciLit)",
          "Future: iterative hard-negative refresh, citation-sentence generation (T5)",
          "Future: newer corpus snapshot, index sharding, popularity debiasing"]),
    ]


def generate_slides(cfg: AppConfig, title: Optional[str] = None, author: Optional[str] = None,
                    out_path: Optional[str] = None) -> str:
    arts = load_artifacts(cfg)
    out_path = Path(out_path) if out_path else artifacts_dir() / "slides.pptx"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    slides = _slides(cfg, arts)
    try:
        from pptx import Presentation
        from pptx.dml.color import RGBColor
        from pptx.util import Inches, Pt
    except Exception as exc:
        logger.warning("python-pptx unavailable (%s); writing markdown outline", exc)
        md = "\n\n".join(f"## {t}\n" + "\n".join(f"- {b}" for b in bs) for t, bs in slides)
        alt = out_path.with_suffix(".md")
        alt.write_text(md, encoding="utf-8")
        return str(alt)

    chart = charts_mod.baseline_chart(arts.get("eval") or {}, run_dir() / "report" / "slide_baseline.png")
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    accent = RGBColor(0x2B, 0x6C, 0xB0)
    for i, (t, bullets) in enumerate(slides):
        slide = prs.slides.add_slide(blank)
        bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(1.1))
        bar.fill.solid(); bar.fill.fore_color.rgb = accent; bar.line.fill.background()
        tf = bar.text_frame; tf.text = t
        tf.paragraphs[0].font.size = Pt(28); tf.paragraphs[0].font.bold = True
        tf.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
        body = slide.shapes.add_textbox(Inches(0.6), Inches(1.5),
                                        Inches(8.3 if (i == 5 and chart) else 12), Inches(5.4))
        bt = body.text_frame; bt.word_wrap = True
        for j, bp in enumerate(bullets):
            p = bt.paragraphs[0] if j == 0 else bt.add_paragraph()
            p.text = "•  " + bp; p.font.size = Pt(20); p.space_after = Pt(10)
        if i == 5 and chart:
            slide.shapes.add_picture(str(chart), Inches(8.9), Inches(1.7), width=Inches(4.0))
        foot = slide.shapes.add_textbox(Inches(0.4), Inches(7.0), Inches(12.5), Inches(0.4))
        foot.text_frame.text = f"{title or cfg.project_title} — {author or cfg.author} ({cfg.student_id})"
        foot.text_frame.paragraphs[0].font.size = Pt(9)
    prs.save(str(out_path))
    logger.info("Slides -> %s", out_path)
    return str(out_path)


__all__ = ["generate_slides"]
