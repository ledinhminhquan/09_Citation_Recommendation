"""BM25 + RRF prefetch, citation-pair construction, and the IR metrics."""

from __future__ import annotations

from citerec.data.citation_pairs import build_training_data, mask_marker, synthesize_local_context
from citerec.models.bm25 import BM25Retriever, tokenize
from citerec.search.hybrid import rrf_fuse
from citerec.training.metrics import evaluate_ir


def test_bm25_and_rrf():
    docs = {"a": "dense passage retrieval question answering",
            "b": "image classification convolutional network",
            "c": "passage retrieval bm25 lexical search"}
    bm = BM25Retriever().index(docs)
    hits = bm.search("passage retrieval", 3)
    assert hits and hits[0][0] in {"a", "c"}
    assert tokenize("The Dense Retrieval!") == ["dense", "retrieval"]
    fused = rrf_fuse([[("a", 1.0), ("b", 0.5)], [("b", 2.0), ("a", 1.0)]], k=60, top=2)
    assert {d for d, _ in fused} == {"a", "b"}


def test_mask_marker_and_local_synthesis():
    assert "[CIT]" in mask_marker("as shown by [12] and (Smith et al., 2019)", "[CIT]")
    from citerec.config import DataConfig
    ctx = synthesize_local_context(
        "We propose a dense retriever. It uses in-batch negatives for contrastive learning.",
        "Dense Passage Retrieval. A dual-encoder for retrieval.", DataConfig())
    assert ctx and "[CIT]" in ctx


def test_build_training_data_seed(cfg):
    data = build_training_data(cfg)
    assert data["source"] == "seed"
    assert data["n_train"] > 0
    assert data["train_triplets"]
    anchor, positive, negative = data["train_triplets"][0]
    assert isinstance(anchor, str) and isinstance(positive, str)
    # seed path exposes both a LOCAL and a GLOBAL held-out eval set
    assert data["eval"]["queries"] and data["eval"]["corpus"] and data["eval"]["relevant"]
    assert "eval_global" in data and data["eval_global"]["queries"]


def test_metrics_single_and_multi_relevant():
    # single-gold (LOCAL): gold 'x' at rank 1
    q = {"q1": "query"}
    rel = {"q1": {"x"}}
    res = evaluate_ir(lambda query, k: [("x", 1.0), ("y", 0.5)], q, rel, ks=(1, 5))
    assert res["recall@1"] == 1.0 and res["mrr@10"] == 1.0 and res["map@10"] == 1.0
    # multi-relevant (GLOBAL): 2 relevant, one retrieved in top-2
    rel2 = {"q1": {"x", "z"}}
    res2 = evaluate_ir(lambda query, k: [("x", 1.0), ("y", 0.5), ("z", 0.4)], q, rel2, ks=(2,))
    assert res2["recall@2"] == 0.5            # 1 of 2 relevant in top-2
    assert 0 < res2["map@10"] <= 1.0
