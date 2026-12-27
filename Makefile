.PHONY: all data encoder retrieval ranking plots llm test
all: data encoder retrieval ranking plots
data:
	bash scripts/download.sh
	python -m esci_ranker.data
encoder:
	python -m esci_ranker.encoder
retrieval:
	python -m esci_ranker.retrieval
ranking:
	python -m esci_ranker.rankers
plots:
	python -m esci_ranker.plots
llm:
	bash scripts/run_llm.sh
test:
	ruff check src tests && pytest -q
