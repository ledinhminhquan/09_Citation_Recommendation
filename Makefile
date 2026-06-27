.PHONY: help install install-all data pairs train train-reranker evaluate demo serve ui test grade report slides autopilot clean

help:
	@echo "Citation Recommendation System — common tasks"
	@echo "  make install        core install (pip install -e .)"
	@echo "  make install-all    full install (.[all])"
	@echo "  make data           prefetch/sanity-check corpus + citation + eval datasets"
	@echo "  make pairs          show generated (context->cited) training triplets"
	@echo "  make train          fine-tune the context->cited bi-encoder (MNRL)"
	@echo "  make train-reranker fine-tune the cross-encoder reranker (BCE)"
	@echo "  make evaluate       retriever vs BM25/zero-shot (Recall/MRR/MAP/nDCG)"
	@echo "  make demo           run the agent on sample citation queries (offline)"
	@echo "  make serve / ui     FastAPI server / + Gradio UI at /ui"
	@echo "  make test report slides autopilot grade"

install:
	pip install -e .

install-all:
	pip install -e ".[all]"

data:
	citerec data

pairs:
	citerec pairs

train:
	citerec --config configs/train.yaml train-retriever

train-reranker:
	citerec --config configs/train.yaml train-reranker

evaluate:
	citerec evaluate

demo:
	citerec demo-agent --tfidf

serve:
	citerec --config configs/infer.yaml serve --host 0.0.0.0 --port 8000

ui:
	citerec serve --ui --host 0.0.0.0 --port 7860

test:
	pytest -q

grade:
	citerec grade

report:
	citerec generate-report

slides:
	citerec generate-slides

autopilot:
	citerec autopilot --no-train

clean:
	rm -rf artifacts __pycache__ .pytest_cache src/*.egg-info build dist
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
