# The advisor

The advisor profiles each column (type, fill rate, distinct values, length, language), guesses its role from its name and
content, and applies fixed rules. The same data always gives the same plan, and each choice has a reason in
`plan.reasons`.

| Column looks like | BM25 weight | Embedded | Filter |
|---|---|---|---|
| Title | 3 | yes | |
| Brand | 2 | yes | yes |
| Category | 1.5 | yes | yes |
| Color, size, material | 1 | yes | yes |
| Bullets, features | 1 | yes | |
| Description | 0.5 | yes | |
| SKU, EAN, model number | 2 | no | |
| Price, stock, rating | | no | yes |
| Cost, margin, supplier, email, notes | | **never** | **never** |

!!! warning "Check what was left out"
    Private columns are recognized by name and by content (such as email addresses). Rules can miss one. Private columns
    that are recognized cannot be added back by editing the plan.

## Constraints

```python
Atlas.advise(source, gpu=True, currency="EUR", labeled_queries=5000)
```

| Constraint | Default | Effect |
|---|---|---|
| `gpu` | `False` | allows a larger embedding model |
| `offline` | `False` | uses only the local model |
| `labeled_queries` | `0` | whether fine-tuning is worthwhile |
| `client_budget_mb` | `20` | largest bundle to send to a browser |
| `private_catalogue` | `False` | keeps everything on the server |
| `currency` | `"USD"` | currency of the price column |

## Model choice

| Situation | Model |
|---|---|
| `offline=True` | `atlas-local`, trained on your catalogue |
| `gpu=True` | `Qwen/Qwen3-Embedding-0.6B` |
| English, CPU | `BAAI/bge-small-en-v1.5` |
| Other languages, CPU | `intfloat/multilingual-e5-small` |

These are starting points based on size and language, not on a benchmark of the models. Compare them on your data with
[`evaluate`](learning.md#compare-models).

## Client or server

The plan places each component. Recommendations can run on the client when the bundle fits the budget and the catalogue is
public. Query embedding, ranking, prices, credentials and the agent interface stay on the server.

## Edit the plan

```python
plan.bm25["brand"] = 4.0
plan.embed.remove("description")
shop = Atlas.build(source, plan=plan)
```

A plan is a Pydantic model: `plan.model_dump_json()` and `Plan.model_validate_json(text)` save and load it.

## Ask an LLM to review it

For the command line and the HTTP API, set `ATLAS_LLM_URL` and `ATLAS_LLM_MODEL` (and `ATLAS_LLM_KEY` if needed) to any
OpenAI-compatible server. This needs the `server` extra. The LLM receives column statistics and up to three short sample
values per column, never those of columns recognized as private. If its answer is invalid, the rules are used.
