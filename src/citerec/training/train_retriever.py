"""Fine-tune the context→cited-paper bi-encoder (sentence-transformers, MNRL).

Contrastive training with MultipleNegativesRankingLoss on ``(anchor, positive[,
negative])`` triplets where the **anchor** is a citation context (or citing
paper), the **positive** is the cited paper, and the optional **negative** is a
mined hard negative (the citation edge is the gold label). A large batch ⇒ more
in-batch negatives ⇒ better contrastive learning; ``CachedMultipleNegativesRanking
Loss`` recovers a large effective negative pool on small GPUs. Resume-safe;
bf16/tf32 on H100/A100. Heavy imports are lazy.
"""

from __future__ import annotations

import json
from typing import Dict, Optional

from ..config import AppConfig
from ..logging_utils import get_logger
from ..models import model_registry as reg
from ..data.citation_pairs import build_training_data, to_hf_dataset

logger = get_logger(__name__)


def train_retriever(cfg: AppConfig, limit: Optional[int] = None, resume: bool = True,
                    base_model: Optional[str] = None) -> Dict:
    import torch
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments, losses)
    from sentence_transformers.training_args import BatchSamplers
    from sentence_transformers.evaluation import InformationRetrievalEvaluator
    from transformers.trainer_utils import get_last_checkpoint

    mc = cfg.model
    model_id = base_model or mc.base_model
    torch.backends.cuda.matmul.allow_tf32 = bool(mc.tf32)
    try:
        torch.backends.cudnn.allow_tf32 = bool(mc.tf32)
    except Exception:
        pass

    data = build_training_data(cfg, limit=limit)
    triplets = data["train_triplets"]
    if limit:
        triplets = triplets[:limit]
    ev = data["eval"]
    logger.info("Training %s on %d triplets (%s) | eval %d queries / %d corpus",
                model_id, len(triplets), data["source"], len(ev["queries"]), len(ev["corpus"]))

    train_ds = to_hf_dataset(triplets)

    model = SentenceTransformer(model_id)
    model.max_seq_length = mc.max_seq_length
    if mc.query_instruction:
        try:
            model.prompts = {"anchor": mc.query_instruction}
        except Exception:
            pass

    if mc.cached_mnrl:
        loss = losses.CachedMultipleNegativesRankingLoss(
            model, scale=mc.mnrl_scale, mini_batch_size=mc.cached_mini_batch_size)
    else:
        loss = losses.MultipleNegativesRankingLoss(model, scale=mc.mnrl_scale)

    evaluator = InformationRetrievalEvaluator(
        queries=ev["queries"], corpus=ev["corpus"], relevant_docs=ev["relevant"],
        name="citerec", ndcg_at_k=[10], mrr_at_k=[10], map_at_k=[10],
        accuracy_at_k=[1, 5, 10], precision_recall_at_k=[5, 10, 20, 50],
        show_progress_bar=False) if ev["queries"] else None

    out_dir = mc.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    args = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir), num_train_epochs=mc.num_train_epochs, learning_rate=mc.learning_rate,
        per_device_train_batch_size=mc.per_device_train_batch_size,
        warmup_ratio=mc.warmup_ratio, weight_decay=mc.weight_decay,
        lr_scheduler_type="cosine", bf16=bool(mc.bf16), fp16=bool(mc.fp16),
        eval_strategy="steps" if evaluator else "no", save_strategy="steps",
        eval_steps=mc.eval_steps, save_steps=mc.save_steps, save_total_limit=2,
        logging_steps=mc.logging_steps, seed=mc.seed, report_to=[],
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        load_best_model_at_end=bool(evaluator),
        metric_for_best_model="eval_citerec_cosine_ndcg@10" if evaluator else None,
        greater_is_better=True)
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=train_ds,
                                         loss=loss, evaluator=evaluator)
    last = get_last_checkpoint(str(out_dir)) if resume and out_dir.exists() else None
    if last:
        logger.info("Resuming from %s", last)
    trainer.train(resume_from_checkpoint=last)

    metrics = {}
    if evaluator is not None:
        try:
            metrics = {k: float(v) for k, v in evaluator(model).items() if isinstance(v, (int, float))}
        except Exception as exc:
            logger.info("final evaluator failed (%s)", exc)

    version = reg.make_version(model_id)
    final_dir = out_dir / version
    model.save(str(final_dir))
    reg.write_metadata(final_dir, version=version, base_model=model_id,
                       dataset_signature={"triplets": len(triplets), "corpus": data["n_corpus"],
                                          "source": data["source"], "cite_dataset": cfg.data.cite_dataset,
                                          "cite_config": cfg.data.cite_config, "seed": cfg.data.seed},
                       metrics=metrics)
    reg.update_latest_pointer(out_dir, final_dir)
    (out_dir / "last_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Retriever training done -> %s", final_dir)
    return {"version": version, "model_dir": str(final_dir), "base_model": model_id,
            "source": data["source"], "n_triplets": len(triplets), "metrics": metrics}


__all__ = ["train_retriever"]
