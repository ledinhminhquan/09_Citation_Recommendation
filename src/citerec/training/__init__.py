"""Training layer: fine-tune the context→cited-paper bi-encoder with
MultipleNegativesRankingLoss, the optional cross-encoder reranker, evaluation
(Recall@k / MRR / MAP / nDCG) and hyper-parameter tuning."""
