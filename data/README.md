# Data directory

**No large datasets are committed** (per the assignment rules and `.gitignore`).
This directory holds download/preparation scripts and small cached artifacts. The
committed, redistributable seed corpus lives under `../sample_data/`.

## Data sources (see `docs/data_description.md` and `docs/data_card.md`)

| Role | Source | License | Notes |
|---|---|---|---|
| **Candidate corpus** | `gfissore/arxiv-abstracts-2021` (HF) | CC0-1.0 | title + abstract + categories + authors → the paper pool to recommend from |
| **Citation supervision** | `allenai/scirepeval` (cite-prediction config) | per-config | real (query-paper → cited-paper) citation edges for training |
| **Held-out eval** | `mteb/scidocs-reranking` / `BeIR/scidocs` (cite view) | see card | held-out citation-recommendation evaluation |
| **Offline fallback** | `sample_data/seed_corpus.jsonl` + `seed_citations.jsonl` | CC0-derived | ~200–500 papers + hand-set citation links → zero-network demo/tests |

## How to fetch

```bash
# download + cache the candidate corpus (and optionally the citation set)
citerec data --corpus-limit 20000
# or via the module
python -m citerec.cli data --corpus-limit 20000
```

The loader **degrades gracefully**: if the HF dataset or network is unavailable
it falls back to the bundled `sample_data/seed_corpus.jsonl`, so every command
(and the test-suite) runs fully offline.

## Layout at runtime (git-ignored)

```
data/
├── cache/        # HF datasets cache, tokenised corpora
├── processed/    # mined citation pairs (anchor=context, positive=cited paper)
└── *.parquet     # materialised corpus / pair tables
```
