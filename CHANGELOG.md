# Changelog

Versions follow [Semantic Versioning](https://semver.org). Before 1.0, minor versions may change the API.

## 0.3.0 (2026-12-28)

### Added
- `Atlas`, a single Python class for everything: advise, build, search, recommend, evaluate, learn, export.
- Search page (`shop.ui()`), examples, documentation, and a Colab notebook that compares pretrained models.
- Optional extras: `hub`, `sql`, `server`, `agent`, `ui`. The core install no longer includes web dependencies.

### Changed
- `learn` judges its choices by a recall depth that fits the catalogue size.
- The ESCI study moved to `research/` and is no longer installed.

### Fixed
- `learn` could switch embeddings off on small catalogues, where all settings tied at recall@100.
- Two builds of the same data now give the same local model.

## 0.2.0 (2026-12-27)

- Advisor, catalogue connectors, BM25F, 1-bit RaBitQ, learning from labels, HTTP API, agent server, browser client.

## 0.1.0 (2026-12-27)

- Study of ranking losses and embedding compression on Amazon's ESCI dataset.
