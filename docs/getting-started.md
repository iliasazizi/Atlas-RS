# Getting started

## Install

Python 3.10 or later.

```bash
pip install "atlas-rs[hub,sql] @ git+https://github.com/iliasazizi/atlas-rs"
```

| Extra | Adds |
|---|---|
| (none) | search, recommendations, the local model, files as sources, the command line |
| `hub` | pretrained models from Hugging Face, and fine-tuning them |
| `sql` | SQL databases (install your database's driver too) |
| `server` | the HTTP API |
| `agent` | the MCP server for AI agents |
| `ui` | a search page |
| `all` | everything above |

To follow along with the sample shop, clone the repository:

```bash
git clone https://github.com/iliasazizi/atlas-rs && cd atlas-rs
pip install -e .
```

## 1. Ask for a plan

```python
from atlas_rs import Atlas

plan = Atlas.advise("examples/data/products.csv", offline=True)
print(plan.summary())
```

```text
BM25 fields      title (x3), brand (x2), category (x1.5), color (x1), description (x0.5)
Embedded fields  title, brand, category, color, description
Filters          brand, category, color, price, in_stock
...
Left out
  supplier_cost: looks private or internal; never indexed, shown or sent to a client
```

Read it, above all **Left out**: this is where you check that private columns were recognized.

## 2. Build

```python
shop = Atlas.build("examples/data/products.csv", plan=plan)
```

`offline=True` trains a small model on your catalogue and downloads nothing. Without it, Atlas picks a pretrained model,
which needs the `hub` extra.

## 3. Search and recommend

```python
shop.search("black running shoes", k=3, filters={"price": {"max": 100}, "in_stock": True})
shop.recommend("P0001", k=3)              # similar to one product
shop.recommend(["P0001", "P0130"], k=3)   # for a history, oldest first
```

Both return a pandas DataFrame. Pass `raw=True` for dicts that also say why each product matched.

## 4. Save

```python
shop.save("indexes/shop")
shop = Atlas.load("indexes/shop")
```

## Next

Every feature has a [runnable example](https://github.com/iliasazizi/atlas-rs/tree/main/examples). If you have real
searches with known good products, start with [Models and learning](guide/learning.md): that is where most quality is won
or lost.
