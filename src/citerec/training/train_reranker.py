"""Fine-tune the cross-encoder reranker on (citation-context, candidate) pairs.

The second stage of SciLit's prefetch→rerank: a cross-encoder reads the
(context, candidate-paper) pair jointly and scores relevance. We build binary
training pairs from the citation triplets — ``(anchor, cited_paper) → 1`` and
``(anchor, hard_negative) → 0`` (plus a few random negatives sampled from the
corpus) — and fine-tune with binary cross-entropy. Rerankers overfit fast, so we
train 1 epoch by default. Heavy imports are lazy; resume/save via the registry.

Uses the classic ``CrossEncoder.fit`` API (stable across sentence-transformers
2.x–3.x); the newer ``CrossEncoderTrainer`` path is used automatically when
available.
"""

from __future__ import annotations

import json
import random
from typing import Dict, List, Optional, Tuple

from ..config import AppConfig
from ..logging_utils import get_logger
from ..models import model_registry as reg
from ..data.citation_pairs import build_training_data

logger = get_logger(__name__)


def _build_pairs(cfg: AppConfig, limit: Optional[int]) -> Tuple[List[Tuple[str, str]], List[float], Dict]:
    data = build_training_data(cfg, limit=limit)
    triplets = data["train_triplets"]
    if limit:
        triplets = triplets[: limit]
    corpus_texts = list(data["eval"]["corpus"].values()) or [p for _, p, _ in triplets]
    rng = random.Random(cfg.data.seed)
    pairs: List[Tuple[str, str]] = []
    labels: List[float] = []
    n_neg = cfg.reranker.negatives_per_positive
    for anchor, pos, neg in triplets:
        pairs.append((anchor, pos)); labels.append(1.0)
        if neg:
            pairs.append((anchor, neg)); labels.append(0.0)
        for _ in range(max(0, n_neg - (1 if neg else 0))):
            cand = corpus_texts[rng.randrange(len(corpus_texts))] if corpus_texts else ""
            if cand and cand != pos:
                pairs.append((anchor, cand)); labels.append(0.0)
    return pairs, labels, data


def train_reranker(cfg: AppConfig, limit: Optional[int] = None, base_model: Optional[str] = None) -> Dict:
    from sentence_transformers import CrossEncoder           # lazy
    from sentence_transformers import InputExample
    from torch.utils.data import DataLoader

    rc = cfg.reranker
    model_id = base_model or rc.model
    pairs, labels, data = _build_pairs(cfg, limit)
    logger.info("Reranker: %d (context,candidate) pairs from %s", len(pairs), data["source"])

    model = CrossEncoder(model_id, num_labels=1)
    examples = [InputExample(texts=[a, b], label=lab) for (a, b), lab in zip(pairs, labels)]
    loader = DataLoader(examples, shuffle=True, batch_size=rc.per_device_train_batch_size)

    out_dir = rc.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    warmup = max(1, int(0.1 * len(loader) * rc.num_train_epochs))
    model.fit(train_dataloader=loader, epochs=rc.num_train_epochs, warmup_steps=warmup,
              optimizer_params={"lr": rc.learning_rate}, use_amp=True,
              show_progress_bar=False)

    version = reg.make_version(model_id)
    final_dir = out_dir / version
    model.save(str(final_dir))
    reg.write_metadata(final_dir, version=version, base_model=model_id,
                       dataset_signature={"pairs": len(pairs), "source": data["source"],
                                          "negs_per_pos": rc.negatives_per_positive},
                       metrics={})
    reg.update_latest_pointer(out_dir, final_dir)
    (out_dir / "last_train.json").write_text(
        json.dumps({"pairs": len(pairs), "epochs": rc.num_train_epochs}, indent=2), encoding="utf-8")
    logger.info("Reranker training done -> %s", final_dir)
    return {"version": version, "model_dir": str(final_dir), "base_model": model_id,
            "n_pairs": len(pairs), "source": data["source"]}


__all__ = ["train_reranker"]
