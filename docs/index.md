# Atlas RS

Point Atlas RS at a product catalogue and get search, recommendations and an interface AI agents can use.

```bash
pip install git+https://github.com/iliasazizi/atlas-rs
```

```python
from atlas_rs import Atlas

shop = Atlas.build("products.csv", offline=True)
shop.search("black running shoes", filters={"price": {"max": 100}})
shop.recommend("P0001")
```

- **[Getting started](getting-started.md)**: from a CSV file to results in five minutes.
- **[The advisor](guide/advisor.md)**: how it chooses fields, filters, model and client/server placement.
- **[Models and learning](guide/learning.md)**: use pretrained models and teach them your shoppers' words.
- **[AI agents](guide/agents.md)**: connect an agent through MCP.
- **[Benchmarks](benchmarks.md)**: measured quality, speed and memory, with what did not work.

!!! note "Alpha software"
    The API may change before version 1.0. The defaults were checked on one dataset, so measure on your own.
