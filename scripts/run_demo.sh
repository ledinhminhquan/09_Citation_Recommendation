#!/usr/bin/env bash
# Offline demo: run the citation-recommendation agent on sample queries (no GPU, no downloads).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
python -m citerec.cli demo-agent --tfidf
echo
echo "--- one LOCAL query ---"
python -m citerec.cli recommend \
  --context "We retrieve passages with a dual-encoder dense retriever that beats BM25 [CITATION]." \
  --tfidf --top-k 5
