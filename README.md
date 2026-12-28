# Atlas RS

Point it at a product catalogue and get search, recommendations and an interface AI agents can use.

- **Connects to your data**: CSV, JSON, Parquet, Python objects, or any SQL database SQLAlchemy supports.
- **Advises you**: which columns to use for BM25, embeddings and filters, which model fits, and what to run on
  the client or the server, with a reason for each choice.
- **Stays small**: 1-bit RaBitQ codes, reranked with full vectors.
- **Learns**: tunes field weights and fine-tunes the model on your labels, and keeps a new model only if unseen
  queries improve.
- **Serves agents**: an MCP server with hard filters, exact prices, and a list of the query words each product
  does *not* match.

## Quick start

```bash
pip install -e '.[hub]'            # leave out [hub] to never use downloaded models

atlas advise products.csv          # prints the plan and its reasons
atlas build products.csv --out indexes/shop --offline
atlas search indexes/shop "red running shoes" --filters '{"price": {"max": 80}}'
atlas recommend indexes/shop P123 P456
```

From a database, with the advice saved, edited and applied:

```bash
atlas advise "postgresql://user:pass@host/db" --table products > plan.json
atlas build  "postgresql://user:pass@host/db" --table products --plan plan.json --out indexes/shop
```

Install the matching database driver yourself (for example `psycopg` or `pymysql`). Tests cover SQLite only.

## Python

```python
from atlas_rs import Atlas

shop = Atlas.build("products.csv", model="BAAI/bge-small-en-v1.5")
shop.search("red running shoes", filters={"price": {"max": 80}})   # a DataFrame
shop.recommend(["P123", "P456"])
shop.evaluate(labels)              # recall of BM25, embeddings and both, with 95% intervals
shop.learn(labels)                 # keeps only what helps on unseen queries
shop.with_model("intfloat/multilingual-e5-small").evaluate(labels)   # compare another model
shop.ui()                          # search page, needs `pip install gradio`
```

[`notebooks/atlas_pretrained_colab.ipynb`](notebooks/atlas_pretrained_colab.ipynb) compares pretrained models on a
Colab GPU and fine-tunes one. The package is packed inside the notebook, so it needs no other file.

## The advisor

It profiles every column (type, fill rate, distinct values, length, language) and applies documented rules:

| Column looks like | BM25 weight | Embedded | Filter | Notes |
|---|---|---|---|---|
| Title | 3 | yes | | |
| Brand | 2 | yes | yes | |
| Category | 1.5 | yes | yes | |
| Color, size, material | 1 | yes | yes | |
| Bullets, features | 1 | yes | | |
| Description | 0.5 | yes | | long text is noisy |
| SKU, EAN, model number | 2 | no | | codes need exact matching |
| Price, stock, rating | | no | yes | |
| Cost, margin, supplier, email, notes | | **never** | **never** | dropped before anything is written |

Private columns are recognized by name and by content. Rules can miss one, so **read the plan before you build**.

**Model choice.** Offline: a small model trained on your catalogue. English on CPU: `bge-small-en-v1.5`. Other
languages on CPU: `multilingual-e5-small`. With a GPU: `Qwen3-Embedding-0.6B`.

**Optional LLM review.** Set `ATLAS_LLM_URL` and `ATLAS_LLM_MODEL` to any OpenAI-compatible server to let a model
adjust the fields. It receives column statistics and up to three short sample values per column, never private
columns. Its answer is checked against the profile, and the rules are used if it is invalid.

## Client or server

| Component | Where | Why |
|---|---|---|
| Similar items, recommendations | client, if the bundle fits your budget and the catalogue is public | history stays on the device |
| Query embedding | server | the model is too big, or must match the index version |
| BM25, hybrid ranking, reranking vectors | server | large, and agents need the same answers |
| Price and stock | server | must be confirmed live |
| Indexing, fine-tuning, credentials | server | raw data and secrets |

```bash
atlas export-client indexes/shop --out public/atlas --max-mb 20
```

```js
import { AtlasClient } from "./atlas/atlas-client.js";
const atlas = await AtlasClient.load("/atlas");
atlas.recommend(["P123", "P456"], 10, (p) => p.price < 80);   // no request, nothing sent
```

Everything in the bundle is public. By default it holds the title, price, links, images and filter columns.

## HTTP API

```json
{"index_dir": "indexes", "sources": {"shop": {"source": "${SHOP_DB_URL}", "table": "products"}}}
```

```bash
export ATLAS_ADMIN_TOKEN=... SHOP_DB_URL=...
atlas serve --config atlas.json    # interactive docs at http://127.0.0.1:8000/docs
```

| Route | Access | Purpose |
|---|---|---|
| `POST /advise` | token | profile a configured source and return the plan |
| `POST /indexes/{name}` | token | build or rebuild an index |
| `POST /indexes/{name}/learn` | token | tune and fine-tune from labels |
| `POST /indexes/{name}/events` | token | load user histories for recommendations |
| `GET /indexes/{name}` | open | filters and client/server placement |
| `POST /indexes/{name}/search`, `/recommend`, `/embed` | open | queries |
| `GET /indexes/{name}/products/{id}` | open | one product |

Callers choose among configured sources and can never pass a path or database URL. Builds and learning run inside
the request, so allow long timeouts. There is no rate limiting: put a gateway in front before exposing it.

## Agent interface

```bash
atlas mcp indexes/shop             # stdio; add --http for streamable HTTP
```

```json
{"mcpServers": {"shop": {"command": "atlas", "args": ["mcp", "/path/to/indexes/shop"]}}}
```

| Tool | What it does |
|---|---|
| `describe_catalog` | size, currency, and every filter with its values |
| `search_catalog` | text query plus hard filters, with pages |
| `get_product` | all indexed details, to verify a requirement |
| `lookup_catalog` | up to 10 products by id |
| `recommend_products` | neighbors of one product or of a history |

An unknown filter is an error that lists the valid ones; it is never silently ignored. Names and result shapes follow
the [Universal Commerce Protocol](https://ucp.dev) catalogue tools, but Atlas RS does not implement its profile
negotiation and is **not** a conformant UCP endpoint. The HTTP mode has no authentication of its own.

## Learning

```bash
atlas learn indexes/shop labels.csv     # query, product_id, label (0 to 1, optional)
```

Queries are split by hash: 80% to learn, 20% held out. In order, it tunes BM25 field weights, fine-tunes a copy of the
model, and balances BM25 against embeddings. Weights are kept if held-out recall does not drop. A model is kept only
if the 95% interval of its gain is above zero.

## Results

Recall@100 of Exact matches on Amazon's [ESCI](https://github.com/amazon-science/esci-data): 482,105 products and 2,000
test queries, on 2 CPU cores, offline, with the small local model. Learning used the 20,888 other labeled queries.

| Setup | Recall@100 | Change (95% CI) |
|---|---|---|
| BM25, title only | 0.527 | |
| BM25, all text in one field | 0.558 | |
| **Advised fields, BM25F** | **0.581** | +0.022 [+0.017, +0.028] over one field |
| Advised hybrid, no labels | 0.583 | +0.003 [-0.000, +0.006] over BM25F: not a clear gain |
| **Hybrid after `learn`** | **0.600** | +0.017 [+0.010, +0.024] over hybrid without labels |

- **Most of the gain comes from choosing fields well**, before any model is trained.
- **Tuning field weights added nothing here** (-0.000 [-0.003, +0.002]): the default weights were already good.
- **Fine-tuning helped the embeddings alone most**: 0.436 to 0.488. The model has no pretraining, so BM25 still leads it.
- An earlier version summed a separate BM25 score per field and did *worse* than one field (0.531 vs 0.552). That test
  result is what prompted the switch to BM25F; the switch itself was checked on validation queries.

**RaBitQ, 1 bit per dimension** (256 dimensions, 40 bytes per product instead of 1,024):

| Candidates reranked, for the top 100 | Overlap with exact search | Time per query |
|---|---|---|
| 100 | 0.618 | 4.4 ms |
| 200 | 0.800 | 4.6 ms |
| 500 | 0.930 | 6.1 ms |
| 1,000 (default) | 0.968 | 7.3 ms |

Reranking also needs the float16 vectors (512 bytes per product). They are memory-mapped from disk. The text index takes
564 bytes per product. The build took 12 minutes with a 5.2 GB memory peak, and learning took 9 minutes. A browser bundle
for 50,000 products is 7.3 MB. Raw numbers: [`results/atlas.json`](results/atlas.json).

Without IVF, 1-bit RaBitQ codes were no more accurate here than plain sign bits (0.630 vs 0.631 overlap before reranking,
500 queries). RaBitQ's advantage showed with IVF residuals (0.695), which Atlas RS uses above 1 million products.

## Limitations

- An index is rebuilt, not updated in place. Each server process keeps its own copy in memory.
- BM25 splits on spaces and punctuation: no stemming, synonyms, typo handling or Chinese/Japanese segmentation.
- Recommendations use content similarity and co-visitation. Co-visitation is tested on synthetic histories only, so
  its quality on real users is unknown.
- The rules and default weights were checked on one dataset (Amazon ESCI, US English).
- Hub models could not be downloaded where this was developed. That path is tested with a tiny random transformer, and
  `bge`, `e5` and `Qwen3` have not been benchmarked yet: the Colab notebook does that.

## Development

```bash
pip install -e '.[dev,hub,benchmark,llm]'
make test                          # needs Node.js for the browser client test
make data && python benchmarks/esci.py
```

The repository also holds an earlier study of ranking losses (listwise, DPO, GRPO) and embedding compression on ESCI,
in [`docs/esci-study.md`](docs/esci-study.md).

## Related

[Rerankers_bench](https://github.com/iliasazizi/Rerankers_bench), my earlier benchmark of rerankers.

MIT licensed. ESCI is distributed by Amazon under Apache 2.0.
