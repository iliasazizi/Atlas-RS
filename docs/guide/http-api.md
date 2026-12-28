# HTTP API

It needs the `server` extra. Declare the sources in a file:

```json
{
  "index_dir": "indexes",
  "sources": {"shop": {"source": "${SHOP_DB_URL}", "table": "products"}}
}
```

`${NAME}` is read from the environment, which keeps passwords out of the file.

```bash
export ATLAS_ADMIN_TOKEN=... SHOP_DB_URL=...
atlas serve --config atlas.json
```

Interactive documentation is then at `http://127.0.0.1:8000/docs`.

| Route | Access | Purpose |
|---|---|---|
| `GET /health` | open | version and index names |
| `POST /advise` | token | the plan for a declared source |
| `POST /indexes/{name}` | token | build or rebuild |
| `POST /indexes/{name}/learn` | token | learn from labels |
| `POST /indexes/{name}/events` | token | load shopping histories |
| `GET /indexes/{name}` | open | filters and client/server placement |
| `POST /indexes/{name}/search` | open | search |
| `POST /indexes/{name}/recommend` | open | recommend |
| `POST /indexes/{name}/embed` | open | query vector for the browser client |
| `GET /indexes/{name}/products/{id}` | open | one product |

```bash
curl -X POST localhost:8000/indexes/shop -H "Authorization: Bearer $ATLAS_ADMIN_TOKEN" \
  -H 'Content-Type: application/json' -d '{"source": "shop"}'
curl -X POST localhost:8000/indexes/shop/search \
  -H 'Content-Type: application/json' -d '{"query": "red shoes", "filters": {"price": {"max": 80}}}'
```

## Before you expose it

- Callers name a declared source; they can never send a path or a database URL.
- Without `ATLAS_ADMIN_TOKEN`, all admin routes are off.
- There is no rate limiting or TLS. Put a gateway in front.
- Building and learning run inside the request, so allow long timeouts. Searches keep using the old index meanwhile.
- Each server process holds its own copy of the index. A rebuild updates only the process that did it; restart the others.
