# In the browser

Similar items and recommendations can run on the shopper's device, from the 1-bit codes. The browsing history then never
leaves the page.

```python
shop.export_browser("public/atlas", fields=["brand", "color", "image_url"], max_mb=20)
```

```js
import { AtlasClient } from "./atlas/atlas-client.js";

const atlas = await AtlasClient.load("/atlas");
atlas.similar("P0001", 5);
atlas.recommend(["P0001", "P0130"], 10, (p) => p.price < 80);   // the last argument filters
```

!!! warning "The bundle is public"
    Anyone can download it. It always holds the id, title and price, plus the `fields` you list. By default these are the
    filter columns, links and images.

## Text search

The query has to be embedded by the server, which then sees the query but not the history:

```js
const r = await fetch("/indexes/shop/embed", { method: "POST", headers: { "Content-Type": "application/json" },
                                               body: JSON.stringify({ query: "red shoes" }) });
atlas.search((await r.json()).vector, 10);
```

This uses embeddings only. For the best ranking, use the server's `/search`.

Results come from 1-bit codes without reranking, so they are less exact than on the server. Export again after each rebuild
or fine-tuning, and confirm prices and stock with the server.
