# Sample data (committed, redistributable)

Small, self-contained artifacts so the demo, the agent and the test-suite run with
**zero network**. Mirrors the built-in seed corpus in `src/citerec/data/samples.py`.

| File | Rows | What |
|---|---|---|
| `seed_corpus.jsonl` | 46 | Well-known NLP/IR/ML papers — `{id, title, abstract, authors, year, categories, cited_ids}` |
| `seed_citations.jsonl` | 94 | The flattened citation graph — `{citing_id, cited_id}` edges among the seed papers |
| `seed_local_contexts.jsonl` | 8 | LOCAL-mode citation contexts — `{context, cited_id, citing_id}` (a marker-masked manuscript sentence → the paper it should cite) |
| `sample_requests.json` | 2 | Example `/recommend` request bodies (one LOCAL, one GLOBAL) |

These power the offline ground truth used by `tests/` and `citerec evaluate`
(LOCAL Recall@k/MRR/MAP, GLOBAL multi-relevant Recall@k). On Colab the full
`gfissore/arxiv-abstracts-2021` corpus + real `allenai/scirepeval` citation edges
are used instead.

Quick try:

```bash
citerec recommend --context "We retrieve passages with a dual-encoder dense retriever that beats BM25 [CITATION]." --tfidf
# -> Dense Passage Retrieval for Open-Domain Question Answering ranks #1
```
