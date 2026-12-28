# Contributing

```bash
git clone https://github.com/iliasazizi/atlas-rs && cd atlas-rs
python -m venv .venv && source .venv/bin/activate
make install       # package, optional interfaces and test tools
make test          # lint and tests; the browser test needs Node.js
make examples
```

Some tests in `tests/research` are skipped without `pip install -e '.[research]'`.

## Rules that protect users

- **Private columns never leave the source.** They must not reach an index, a log, an LLM or a browser bundle.
- **Nothing is silently ignored.** An unknown filter, column or id is an error that says what is valid.
- **Defaults follow measurements.** Choose on validation queries, report on test queries, give an interval, and write
  down what did not work.
- **The core stays small.** New dependencies go in an extra and are loaded with `atlas_rs._extras.need`.

## Where things are

| Path | Contents |
|---|---|
| `src/atlas_rs/atlas.py` | the public `Atlas` class |
| `src/atlas_rs/profile.py`, `advisor.py` | column profiling, and the rules that turn it into a plan |
| `src/atlas_rs/engine.py`, `lexical.py`, `vectors.py` | search, BM25F, RaBitQ |
| `src/atlas_rs/models.py`, `finetune.py` | embedding models, learning from labels |
| `src/atlas_rs/api.py`, `agent.py`, `browser.py`, `ui.py`, `cli.py` | interfaces |
| `benchmarks/`, `research/` | full-catalogue benchmark, and an earlier study; not installed |

## Releasing

Update `__version__` in `src/atlas_rs/__init__.py` and `CHANGELOG.md`, run `make notebook`, then publish a GitHub
release. `release.yml` uploads to PyPI once trusted publishing is configured there.
