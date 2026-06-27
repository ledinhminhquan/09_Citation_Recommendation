"""Search layer: the two-stage prefetch (dense ∥ BM25 → RRF) + gated rerank
engine, candidate filtering (self-citation / duplicates), and context parsing /
query expansion."""
