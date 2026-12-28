# Examples

Run them from anywhere. They use a small invented shop in [`data/`](data) (300 products), so they show the features and say
nothing about real quality.

```bash
pip install -e '.[dev]'
python examples/01_quickstart.py
```

| Example | Shows | Extra |
|---|---|---|
| [`01_quickstart.py`](01_quickstart.py) | plan, build, search, recommend, save | |
| [`02_database.py`](02_database.py) | index a SQL table or query | `sql` |
| [`03_edit_the_plan.py`](03_edit_the_plan.py) | change the advisor's choices | |
| [`04_learn_from_searches.py`](04_learn_from_searches.py) | teach new words, measure on unseen queries | |
| [`05_recommend_from_history.py`](05_recommend_from_history.py) | add what people buy together | |
| [`06_pretrained_model.py`](06_pretrained_model.py) | compare Hugging Face models (downloads one) | `hub` |
| [`07_http_api.py`](07_http_api.py) | serve and query over HTTP | `server` |
| [`08_agent.py`](08_agent.py) | what an AI agent sees through MCP | `agent` |
| [`browser/`](browser) | recommendations in a web page, without a server | |

`make examples` runs them all except the one that downloads a model.
