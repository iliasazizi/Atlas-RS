# Atlas RS

[![CI](https://github.com/iliasazizi/atlas-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/iliasazizi/atlas-rs/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Product search and recommendation over any catalogue.** Point it at a file or a database: it works out which columns to
search, builds a hybrid index, learns from your labels, and gives AI agents a reliable way to find products.

```python
from atlas_rs import Atlas

shop = Atlas.build("products.csv", offline=True)      # or a DataFrame, or a database URL
shop.search("black running shoes", k=3, filters={"price": {"max": 100}, "in_stock": True})
shop.recommend("P0001")
```

The search returns a DataFrame (main columns shown):

```text
      id                          title  price
0  P0011   Corvane running shoes, black  94.17
1  P0002   Alderway running shoes, blue  55.82
2  P0003  Alderway running shoes, green  49.31
```

![The search page, showing filters and results for "black running shoes"](docs/images/search-page.png)

## Why Atlas RS

- **It explains its choices.** An advisor profiles your columns and proposes fields, filters, a model, and what to run on
  the client or the server, with a reason for each. Columns that look private, such as supplier cost, are left out.
- **It is small.** Vectors are searched as 1-bit RaBitQ codes, then reranked: 40 bytes per product in the search index
  instead of 1,024.
- **It learns safely.** Fine-tuning is kept only when queries it never saw clearly improve.
- **It is built for agents.** Filters are never silently ignored, and each result lists the words of the query it does *not*
  match.
- **It can keep histories private.** Recommendations can run in the browser, with nothing sent.

## Install

```bash
pip install "atlas-rs[hub,sql] @ git+https://github.com/iliasazizi/atlas-rs"
```

The core has no web framework, and `offline=True` never downloads a model. Add what you use: `hub` (Hugging Face models), `sql`,
`server` (HTTP API), `agent` (MCP), `ui` (search page), or `all`.

## How to use it

**See the plan before you build**

```python
plan = Atlas.advise("products.csv")
print(plan.summary())              # read "Left out" to check that private columns were recognized
plan.bm25["brand"] = 4.0           # change anything
shop = Atlas.build("products.csv", plan=plan)
```

**Use a pretrained model, or compare several**

```python
shop = Atlas.build("products.csv", model="BAAI/bge-small-en-v1.5")
shop.with_model("intfloat/multilingual-e5-small").evaluate(test_labels, k=10)
```

**Teach it your shoppers' words**

```python
shop.learn(train_labels)           # query, product_id, and optionally label
shop.evaluate(test_labels)         # recall with 95% intervals
shop.save("indexes/shop")
```

**Give it to an AI agent, an application or a person**

```bash
atlas mcp indexes/shop             # MCP server
atlas serve --config atlas.json    # HTTP API
```

```python
shop.ui()                          # search page
```

The [documentation](docs/index.md) covers each part: [getting started](docs/getting-started.md),
[advisor](docs/guide/advisor.md), [learning](docs/guide/learning.md), [agents](docs/guide/agents.md),
[HTTP API](docs/guide/http-api.md), [browser](docs/guide/browser.md). Every feature has a [runnable example](examples).

## Results

Recall@100 on 482,105 real Amazon products ([ESCI](https://github.com/amazon-science/esci-data)), 2,000 test queries, on
2 CPU cores with the small local model:

| Setup | Recall@100 |
|---|---|
| BM25, all text in one field | 0.558 |
| Atlas RS, advised fields | 0.581 |
| Atlas RS, after `learn` | **0.599** |

[Benchmarks](docs/benchmarks.md) has the intervals, speed, memory, and what did not work.

## Status

Alpha: the API may change before 1.0. Know these limits before you rely on it:

- Pretrained models have not been benchmarked yet. [This Colab notebook](notebooks/atlas_pretrained_colab.ipynb) does it.
- Defaults were checked on one dataset (US English), and co-purchase recommendations only on invented histories.
- An index is rebuilt, not updated in place.
- There is no stemming, synonym or typo handling, and no Chinese or Japanese word segmentation.
- The API has no rate limiting, and the MCP server over HTTP has no authentication. See [SECURITY.md](SECURITY.md).

## Contributing

Bug reports and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).

To cite Atlas RS, use [CITATION.cff](CITATION.cff). Related: [Rerankers_bench](https://github.com/iliasazizi/Rerankers_bench).

[MIT license](LICENSE). ESCI is distributed by Amazon under Apache 2.0. Atlas RS is not affiliated with Amazon.
