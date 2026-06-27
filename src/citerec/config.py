"""Typed configuration + YAML loader for the Citation Recommendation system.

Single source of truth for the candidate-paper corpus, the citation-edge
supervision, the trainable context→cited-paper bi-encoder, the cross-encoder
reranker, the prefetch→rerank search settings, the agent decision thresholds and
serving. Paths come from environment variables so nothing is hard-coded.

Environment overrides
---------------------
* ``CITEREC_ARTIFACTS_DIR`` – base for data/models/index/runs (Drive on Colab)
* ``CITEREC_DATA_DIR``      – corpus / mined citation pairs cache
* ``CITEREC_MODEL_DIR``     – trained models (retriever + reranker)
* ``CITEREC_INDEX_DIR``     – FAISS index + paper store
* ``CITEREC_RUN_DIR``       – eval/benchmark/analysis JSON
* ``HF_HOME``               – HuggingFace cache
* ``CITEREC_LLM_API_KEY``   – optional key for the LLM citation-reasoning brain

Verified ids (confirmed on the HF Hub during research — keep exact):
  corpus    gfissore/arxiv-abstracts-2021        CC0-1.0     (candidate pool)
  cite-data allenai/scirepeval :: cite_prediction ODC-BY/research (query/pos/neg)
  eval      BeIR/scidocs (+ BeIR/scidocs-qrels)  CC-BY-SA-4.0
  bi-enc    BAAI/bge-small-en-v1.5 (default,384d,MIT) · malteos/scincl (768d,MIT)
            · allenai/specter2_base (768d,Apache) — domain upgrades
  reranker  cross-encoder/ms-marco-MiniLM-L6-v2  Apache-2.0
            · BAAI/bge-reranker-base (MIT) — stronger alt
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def _env(key: str, default: Optional[str] = None) -> Optional[str]:
    v = os.environ.get(key)
    return v if v not in (None, "") else default


def artifacts_dir() -> Path:
    return Path(_env("CITEREC_ARTIFACTS_DIR", "artifacts")).expanduser()


def data_dir() -> Path:
    return Path(_env("CITEREC_DATA_DIR", str(artifacts_dir() / "data"))).expanduser()


def model_dir() -> Path:
    return Path(_env("CITEREC_MODEL_DIR", str(artifacts_dir() / "models"))).expanduser()


def index_dir() -> Path:
    return Path(_env("CITEREC_INDEX_DIR", str(artifacts_dir() / "index"))).expanduser()


def run_dir() -> Path:
    return Path(_env("CITEREC_RUN_DIR", str(artifacts_dir() / "runs"))).expanduser()


# ─────────────────────────────────────────────────────────────────────────────
# Sub-configs
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DataConfig:
    """Candidate corpus + citation-edge supervision (see docs/data_description.md)."""
    # ---- candidate-paper corpus (the pool we recommend FROM) -----------------
    # PRIMARY (VERIFIED): gfissore/arxiv-abstracts-2021 (CC0; title+abstract+categories+authors).
    hf_corpus: str = "gfissore/arxiv-abstracts-2021"
    hf_corpus_config: str = ""
    hf_corpus_split: str = "train"
    title_col: str = "title"
    abstract_col: str = "abstract"
    category_col: str = "categories"
    authors_col: str = "authors"
    versions_col: str = "versions"        # parse year from here / from the arXiv id
    corpus_limit: int = 20000             # max candidate papers to index
    use_hf_corpus: bool = True
    # ---- citation supervision (the gold edges we TRAIN on) -------------------
    # PRIMARY (VERIFIED): allenai/scirepeval :: cite_prediction — (query,pos,neg) triplets,
    #   each a struct {doc_id,title,abstract,sha,corpus_id}. cite_prediction_new = 6.2M for scale.
    cite_dataset: str = "allenai/scirepeval"
    cite_config: str = "cite_prediction"          # or "cite_prediction_new" (6.2M) on H100
    cite_split: str = "train"
    use_hf_cite: bool = True
    max_train_triplets: int = 100000              # cap pairs pulled for training
    # ---- held-out real IR eval (VERIFIED): BeIR/scidocs (+ qrels) -----------
    ir_eval_dataset: str = "BeIR/scidocs"
    ir_eval_qrels: str = "BeIR/scidocs-qrels"
    eval_queries: int = 1000                      # cap eval queries
    # ---- LOCAL-mode supervision -------------------------------------------
    # No permissive ready-made (context→cited title+abstract) set covers arXiv broadly,
    # so LOCAL pairs are SYNTHESIZED from the real citation edges: take the citing
    # abstract's most-relevant sentence as the (marker-masked) local context.
    synth_local_pairs: bool = True
    local_context_chars: int = 240                # HAtten uses ~200 chars around the marker
    cite_marker_token: str = "[CIT]"              # masks the citation marker so the model can't cheat
    # ---- splitting / reproducibility ----------------------------------------
    pairs_per_paper: int = 2
    seed: int = 42


@dataclass
class ModelConfig:
    """Trainable context→cited-paper bi-encoder (sentence-transformers, MNRL)."""
    # default = lightweight, runs on T4 + offline tests (384-dim, MIT). VERIFIED.
    base_model: str = "BAAI/bge-small-en-v1.5"
    base_model_fallback: str = "sentence-transformers/all-MiniLM-L6-v2"
    # domain upgrades for Colab (768-dim — keep the FAISS index dim consistent!):
    #   malteos/scincl (MIT, citation-graph pretrained — closest prior),
    #   allenai/specter2_base (Apache).  Set via configs/train.yaml on H100.
    query_instruction: str = ""           # bge s2p prompt (optional; "" after fine-tune)
    max_seq_length: int = 256
    normalize_embeddings: bool = True
    # training (SentenceTransformerTrainer / MultipleNegativesRankingLoss)
    num_train_epochs: int = 2             # 1–3; 2 is the sweet spot for ~0.7M triplets
    learning_rate: float = 2.0e-5
    per_device_train_batch_size: int = 128    # large batch => more in-batch negatives
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    mnrl_scale: float = 20.0              # = 1/temperature for the contrastive loss
    use_hard_negatives: bool = True       # consume the `neg` column + BM25-mined hard negs
    cached_mnrl: bool = False             # CachedMultipleNegativesRankingLoss (T4/low-VRAM)
    cached_mini_batch_size: int = 16
    bf16: bool = True
    fp16: bool = False
    tf32: bool = True
    eval_steps: int = 500
    save_steps: int = 500
    logging_steps: int = 100
    seed: int = 42
    output_subdir: str = "retriever"

    @property
    def output_dir(self) -> Path:
        return model_dir() / self.output_subdir


@dataclass
class RerankerConfig:
    """Optional cross-encoder reranker (the fine, second stage = SciLit rerank)."""
    model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"   # Apache, 22.7M. VERIFIED.
    # stronger alt on L4/A100: BAAI/bge-reranker-base (MIT, 278M)
    top_k_rerank: int = 100               # SciLit reranks ~top-100 (HAtten "rerank few")
    enabled: bool = True
    # reranker training (CrossEncoderTrainer / BCE on (context, candidate) pairs)
    num_train_epochs: int = 1             # rerankers overfit fast
    learning_rate: float = 2.0e-5
    per_device_train_batch_size: int = 64
    negatives_per_positive: int = 6       # from the prefetcher top-K minus gold
    output_subdir: str = "reranker"

    @property
    def output_dir(self) -> Path:
        return model_dir() / self.output_subdir


@dataclass
class SearchConfig:
    """Two-stage prefetch (dense ∥ BM25 → RRF) + gated rerank settings."""
    prefetch_k: int = 200                 # candidates pulled per strategy before rerank
    final_k: int = 10                     # recommendations returned
    rrf_k: int = 60                       # RRF constant
    use_bm25: bool = True
    use_dense: bool = True
    related_k: int = 10                   # "more like this" neighbours for /related
    max_abstract_chars: int = 320         # snippet length in the response


@dataclass
class AgentConfig:
    """Agent decision thresholds (D1–D5) + optional LLM citation-reasoning brain."""
    # D1 — mode routing (local vs global)
    local_max_context_words: int = 60     # local_context ≤ this (≈200 chars) => LOCAL
    # D2 — self-citation / already-cited filter
    exclude_self: bool = True
    self_title_sim: float = 0.95          # title cosine ≥ this (+author overlap) => self-cite
    show_already_cited: bool = False      # GLOBAL may keep already-cited (flagged)
    # D3 — prefetch-coverage gate (widen when thin)
    min_candidates: int = 30              # pool below this => widen
    min_top_score: float = 0.40           # best raw cosine below this => widen
    max_widen_attempts: int = 2
    widen_factor: int = 2                 # multiply prefetch_k each widen
    # D4 — rerank gate (cost/benefit)
    rerank_margin: float = 0.05           # head within this score margin => ambiguous => rerank
    rerank_big_pool: int = 100            # large pool => rerank regardless
    # D5 — confidence / abstain gate
    abstain_local: float = 0.35           # best final score below this (LOCAL) => abstain
    abstain_global: float = 0.25          # GLOBAL threshold
    abstain_hard_floor: float = 0.15      # brain can never un-abstain below this
    # optional cloud brain (off by default; the agent runs fully on rules)
    llm_fallback_enabled: bool = False
    llm_model: str = "claude-haiku-4-5-20251001"
    llm_api_key_env: str = "CITEREC_LLM_API_KEY"
    # optional citation-sentence generation (D6, off by default)
    generate_citation_sentence: bool = False


@dataclass
class ServingConfig:
    model_version: str = "v1"
    api_title: str = "Citation Recommendation API"
    api_version: str = "1.0.0"
    log_queries: bool = True
    query_log_subdir: str = "query_logs"
    max_context_len: int = 4000

    @property
    def query_log_path(self) -> Path:
        return run_dir() / self.query_log_subdir / "queries.jsonl"


@dataclass
class AppConfig:
    project_title: str = "Citation Recommendation System"
    author: str = "Le Dinh Minh Quan"
    student_id: str = "23127460"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    reranker: RerankerConfig = field(default_factory=RerankerConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    serving: ServingConfig = field(default_factory=ServingConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_SECTIONS = {"data": DataConfig, "model": ModelConfig, "reranker": RerankerConfig,
             "search": SearchConfig, "agent": AgentConfig, "serving": ServingConfig}


def _build(cls, raw: Optional[Dict[str, Any]]):
    raw = raw or {}
    known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    return cls(**{k: v for k, v in raw.items() if k in known})


def load_config(path: Optional[str | os.PathLike] = None) -> AppConfig:
    raw: Dict[str, Any] = {}
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config not found: {p}")
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    top = {k: raw[k] for k in ("project_title", "author", "student_id") if k in raw}
    sections = {name: _build(cls, raw.get(name)) for name, cls in _SECTIONS.items()}
    return AppConfig(**top, **sections)


def save_config(cfg: AppConfig, path: str | os.PathLike) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8")


def ensure_dirs() -> Dict[str, Path]:
    dirs = {"artifacts": artifacts_dir(), "data": data_dir(), "models": model_dir(),
            "index": index_dir(), "runs": run_dir()}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


__all__ = ["DataConfig", "ModelConfig", "RerankerConfig", "SearchConfig", "AgentConfig",
           "ServingConfig", "AppConfig", "load_config", "save_config", "ensure_dirs",
           "artifacts_dir", "data_dir", "model_dir", "index_dir", "run_dir"]
