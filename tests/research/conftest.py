from importlib.util import find_spec

# These need `pip install -e '.[research]'`.
collect_ignore = [] if find_spec("bm25s") and find_spec("lightgbm") else ["test_retrieval.py"]
