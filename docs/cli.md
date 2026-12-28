# Command line

```bash
atlas advise products.csv > plan.json                       # the summary goes to the screen, the JSON to the file
atlas build products.csv --plan plan.json --out indexes/shop
atlas search indexes/shop "red shoes" --filters '{"price": {"max": 80}}'
atlas recommend indexes/shop P0001 P0130
atlas learn indexes/shop labels.csv
atlas export-client indexes/shop --out public/atlas
atlas serve --config atlas.json
atlas mcp indexes/shop
```

`advise` and `build` accept a file or a database URL (with `--table` or `--query`), and these options:

| Option | Effect |
|---|---|
| `--offline` | use only the local model |
| `--gpu` | allow a larger model |
| `--currency EUR` | currency of the price column |
| `--limit 1000` | read only the first rows |
| `--labeled-queries N` | how many labeled queries you have |
| `--client-budget-mb N`, `--private-catalogue` | decide what may run in the browser |

Run `atlas <command> --help` for the rest.
