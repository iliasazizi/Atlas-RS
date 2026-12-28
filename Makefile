.PHONY: install test lint examples docs data benchmark study notebook
install:
	pip install -e '.[dev]'
test: lint
	pytest -q
lint:
	ruff check .
examples:
	python scripts/run_examples.py
docs:
	mkdocs build --strict
notebook:
	python scripts/make_colab.py
data:
	bash scripts/download_esci.sh
	python -m atlas_rs.datasets.esci
benchmark:
	python benchmarks/esci.py
study:
	python -m research.esci.encoder
	python -m research.esci.retrieval
	python -m research.esci.rankers
	python -m research.esci.plots
