"""Citation Recommendation System — given a citation context (a sentence/passage
in a manuscript) or a whole query paper, recommend the papers that should be
cited. A two-stage **prefetch → rerank** pipeline (hybrid dense + BM25 + RRF
prefetch over a paper corpus, then a gated cross-encoder reranker) wrapped in an
agentic finite-state machine with local/global mode detection, self-citation and
duplicate filtering, and an abstain gate. The trainable core is a fine-tuned
context→cited-paper bi-encoder.
"""

__version__ = "1.0.0"
