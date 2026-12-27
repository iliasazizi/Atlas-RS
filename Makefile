.PHONY: all data encoder retrieval ranking plots llm test benchmark
all: data encoder retrieval ranking plots
data:
	bash scripts/download.sh
	python -m atlas_rs.esci.data
encoder:
	python -m atlas_rs.esci.encoder
retrieval:
	python -m atlas_rs.esci.retrieval
ranking:
	python -m atlas_rs.esci.rankers
plots:
	python -m atlas_rs.esci.plots
llm:
	bash scripts/run_llm.sh
test:
	ruff check src tests benchmarks && pytest -q
benchmark:
	python benchmarks/esci.py
