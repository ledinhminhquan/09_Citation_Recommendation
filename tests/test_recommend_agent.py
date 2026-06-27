"""Engine primitives + the end-to-end citation agent (TF-IDF + BM25 + identity
reranker over the seed corpus, fully offline) + the decision-point helpers."""

from __future__ import annotations

from citerec.agent.citation_agent import CitationAgent
from citerec.agent.policy import abstain_gate, coverage_gate, detect_mode, rerank_gate
from citerec.config import AppConfig
from citerec.search.engine import CiteEngine, normalize_title
from citerec.search.expand import build_query_text, parse_context


def _cfg():
    c = AppConfig()
    c.data.use_hf_corpus = False
    c.data.use_hf_cite = False
    return c


def test_engine_primitives():
    eng = CiteEngine.from_config(_cfg(), load_model=False)
    assert len(eng.papers) >= 40
    assert eng.dense.name == "tfidf"
    assert eng.bm25_search("dense passage retrieval", 5)
    fused, top_raw = eng.prefetch("dense passage retrieval question answering", 20, intent="hybrid")
    assert fused and isinstance(top_raw, float)
    rel = eng.related("bert2018", 3)
    assert isinstance(rel, list) and "bert2018" not in rel


def test_self_citation_filter():
    eng = CiteEngine.from_config(_cfg(), load_model=False)
    # the citing paper's own title must be detected + excluded
    self_id = eng.detect_self("Dense Passage Retrieval for Open-Domain Question Answering")
    assert self_id == "dpr2020"
    cands = [("dpr2020", 0.9), ("bert2018", 0.8), ("bm25_2009", 0.7)]
    kept, stats = eng.filter_candidates(cands, exclude_ids=["bert2018"],
                                        citing_title="Dense Passage Retrieval for Open-Domain Question Answering")
    ids = [c for c, _ in kept]
    assert "dpr2020" not in ids and "bert2018" not in ids   # self + already-cited dropped
    assert stats["dropped_self"] == 1 and stats["dropped_cited"] == 1


def test_agent_local_mode():
    agent = CitationAgent(_cfg(), load_model=False)
    job = agent.recommend("We retrieve passages with a dual-encoder dense retriever that beats BM25 [CITATION].",
                          mode="auto", save=False)
    sd = job.to_dict()
    assert sd["mode"] == "local"
    assert sd["status"] == "completed"
    assert sd["n_recommendations"] >= 1
    # the five decision points must all fire
    assert {d["id"] for d in sd["decisions"]} >= {"D1", "D2", "D3", "D4", "D5"}
    assert all(t["ok"] for t in sd["trace"])
    # the DPR paper should be the top recommendation for this context
    assert sd["recommendations"][0]["paper_id"] == "dpr2020"


def test_agent_global_mode_excludes_self():
    agent = CitationAgent(_cfg(), load_model=False)
    job = agent.recommend("", citing_title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
                          citing_abstract="We combine a pretrained seq2seq model with a dense retriever over Wikipedia.",
                          mode="global", save=False)
    sd = job.to_dict()
    assert sd["mode"] == "global"
    ids = [r["paper_id"] for r in sd["recommendations"]]
    assert "rag2020" not in ids          # the citing paper itself is filtered out
    assert len(ids) >= 1


def test_decision_helpers():
    ac = AppConfig().agent
    # D1 mode routing
    assert detect_mode({"local_context": "a short claim", "context_words": 4, "marker_present": True},
                       "auto", ac)["mode"] == "local"
    assert detect_mode({"local_context": "", "citing_title": "Some Paper", "context_words": 0},
                       "auto", ac)["mode"] == "global"
    # D3 coverage gate
    assert coverage_gate(2, 0.1, 0, ac)["needs_widen"] is True
    assert coverage_gate(50, 0.8, 0, ac)["needs_widen"] is False
    assert coverage_gate(2, 0.1, ac.max_widen_attempts, ac)["needs_widen"] is False   # attempts exhausted
    # D4 rerank gate
    assert rerank_gate([("a", 0.10), ("b", 0.099), ("c", 0.05)], ac)["rerank"] is True
    assert rerank_gate([("a", 0.9), ("b", 0.1), ("c", 0.05)], ac)["rerank"] is False
    # D5 abstain gate (only gates non-reranked raw scores)
    assert abstain_gate(0.1, "local", False, ac)["abstain"] is True
    assert abstain_gate(0.9, "local", False, ac)["abstain"] is False
    assert abstain_gate(0.1, "local", True, ac)["abstain"] is False   # reranked => CE logits, no raw-score gate


def test_context_parsing():
    parsed = parse_context({"context": "transformers improve rerankers but are slow [CITATION].",
                            "citing_title": "T"}, local_chars=240, marker_token="[CIT]")
    assert parsed["marker_present"] is True
    assert "[CIT]" in parsed["local_context"]
    assert "[CITATION]" not in parsed["local_context"]
    q = build_query_text(parsed, "local")
    assert "transformers" in q
    assert normalize_title("Dense  Passage, Retrieval!") == "dense passage retrieval"
