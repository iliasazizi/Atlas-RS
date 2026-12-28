# AI agents

Atlas RS includes an MCP server, so an agent can search your catalogue as a tool. It needs the `agent` extra.

```bash
atlas mcp indexes/shop            # stdio
atlas mcp indexes/shop --http     # streamable HTTP
```

Configuration for an MCP client:

```json
{"mcpServers": {"shop": {"command": "atlas", "args": ["mcp", "/full/path/to/indexes/shop"]}}}
```

## Tools

| Tool | Purpose |
|---|---|
| `describe_catalog` | size, currency, and each filter with its values |
| `search_catalog` | free text plus hard filters, in pages |
| `get_product` | every indexed detail of a product |
| `lookup_catalog` | up to 10 products by id |
| `recommend_products` | similar products, or products for a history |

## Designed for agents

- **Hard limits stay hard.** A price limit is a filter, not a hint in the text.
- **Mistakes are visible.** An unknown filter returns an error with the valid ones, so the agent can correct itself.
- **Unconfirmed wishes are listed.** Each result names the query words not found in the product. The agent is told to check
  them before claiming the product has them.
- **Prices are integers** in minor units: `1899` with `USD` is $18.99.

Tool names and result shapes follow the catalogue tools of the [Universal Commerce Protocol](https://ucp.dev). Atlas RS does
not implement its profile negotiation, so it is not a conformant UCP endpoint.

!!! warning
    The HTTP mode has no authentication. Keep it local or put an authenticated proxy in front.
