"""Gradio UI for the Citation Recommendation system.

Two inputs: (A) a manuscript paragraph with a ``[CITATION]`` marker (LOCAL mode),
or (B) a query paper's title + abstract (GLOBAL mode) → a ranked table of papers
to cite with reasons + the agent's decision trace + a draft citing sentence.
``gradio`` is imported lazily.
"""

from __future__ import annotations

from typing import Optional

from ..config import AppConfig
from ..logging_utils import get_logger

logger = get_logger(__name__)


def build_ui(cfg: Optional[AppConfig] = None):
    import gradio as gr  # lazy
    from ..agent.citation_agent import CitationAgent

    cfg = cfg or AppConfig()
    agent = CitationAgent(cfg, load_model=True)

    def do_recommend(context, title, abstract, mode, top_k):
        if not (context.strip() or title.strip() or abstract.strip()):
            return "Enter a citation context or a paper title/abstract.", ""
        job = agent.recommend(context, citing_title=title, citing_abstract=abstract,
                              mode=mode, top_k=int(top_k), save=False)
        sd = job.to_dict()
        if sd["status"] == "abstained":
            head = f"**No confident citation found** (mode: `{sd['mode']}`) — the system abstained " \
                   "rather than suggest a weak citation."
        else:
            head = f"**{sd['n_recommendations']} recommended citations** · mode: `{sd['mode']}`"
        md = [head]
        for r in sd["recommendations"]:
            cats = " ".join(r["categories"][:3])
            yr = f" · {r['year']}" if r.get("year") else ""
            md.append(f"\n**{r['rank']}. {r['title']}**  \n_{r['authors']}{yr}_ · `{cats}` · "
                      f"score {r['score']:.3f}{' · reranked' if r['reranked'] else ''}  \n"
                      f"{r['abstract'][:240]}  \n<sub>{r['reason']}</sub>")
        if sd["metrics"].get("citation_sentence"):
            md.append(f"\n> **Draft citing sentence:** {sd['metrics']['citation_sentence']}")
        dec = "**Agent decisions:** " + " · ".join(
            f"{d['id']}:{d['branch']}" + ("🧠" if d.get("llm_used") else "") for d in sd["decisions"])
        dec += f"  \n**Latency:** {sd['metrics'].get('latency_ms','?')} ms"
        return "\n".join(md), dec

    with gr.Blocks(title=cfg.project_title) as demo:
        gr.Markdown(f"# 📚 {cfg.project_title}\nRecommend the papers a manuscript should **cite** — a "
                    "two-stage prefetch→rerank pipeline (dense + BM25 + RRF → cross-encoder) driven by an "
                    "agentic FSM with local/global mode detection, self-citation filtering and an abstain gate.")
        with gr.Row():
            with gr.Column(scale=3):
                context = gr.Textbox(label="Citation context (LOCAL) — mark the slot with [CITATION]",
                                     lines=3,
                                     value="Our retriever is a dual-encoder trained with in-batch "
                                           "negatives, following the dense passage retrieval approach [CITATION].")
                with gr.Accordion("Optional: citing paper metadata / GLOBAL mode", open=False):
                    title = gr.Textbox(label="Citing paper title", value="")
                    abstract = gr.Textbox(label="Citing paper abstract", lines=3, value="")
            with gr.Column(scale=1):
                mode = gr.Radio(["auto", "local", "global"], value="auto", label="Mode")
                top_k = gr.Slider(1, 20, value=10, step=1, label="Top-k")
                btn = gr.Button("Recommend citations", variant="primary")
        dec = gr.Markdown()
        results = gr.Markdown(label="Recommended citations")
        btn.click(do_recommend, [context, title, abstract, mode, top_k], [results, dec])
        context.submit(do_recommend, [context, title, abstract, mode, top_k], [results, dec])
    return demo


def launch(server_name: str = "0.0.0.0", server_port: int = 7860, share: bool = False) -> None:
    build_ui().launch(server_name=server_name, server_port=server_port, share=share)


__all__ = ["build_ui", "launch"]
