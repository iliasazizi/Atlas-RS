# Search and filters

```python
shop.search("waterproof hiking boots", k=10, filters={"brand": ["Alderway", "Corvane"], "price": {"min": 50, "max": 150}})
```

## Ranking modes

| `mode` | Uses | Good for |
|---|---|---|
| `"hybrid"` (default) | both lists, merged by weighted reciprocal rank | most searches |
| `"bm25"` | words, with BM25F over the plan's fields | codes, model numbers, exact names |
| `"dense"` | embeddings | descriptions in the shopper's own words |

## Filters

| Filter | Meaning |
|---|---|
| `{"brand": "Corvane"}` | equals, ignoring case |
| `{"brand": ["Corvane", "Dunmora"]}` | any of these |
| `{"price": {"min": 50, "max": 150}}` | range, inclusive; either end is optional |

Different fields are combined with AND. Every result satisfies every filter, in every mode. A product with a missing value
does not match a filter on that field. An unknown field raises an error that lists the valid ones.

`shop.engine.facets()` returns each filter with its range or most common values.

## Why a product matched

```python
shop.search("waterproof black running shoes", k=1, raw=True)[0]["why"]
```

```python
{"matched": {"title": ["black", "running", "shoes"], ...}, "missing": ["waterproof"], "ranks": {"bm25": 1, "dense": 1}}
```

`missing` lists query words found in none of the product's fields. It is a literal word check: "sneakers" counts as missing
from "running shoes" even when embeddings matched them.

## How it works

- **BM25F** adds weighted word counts across fields before saturation, so repeating a word in every field does not inflate
  the score. Weights apply at query time.
- **RaBitQ** stores one bit per dimension. The best 2,000 or more are then scored with the full vectors,
  which are memory-mapped from disk after loading. Above one million products the codes are grouped in
  clusters.

BM25 splits text on spaces and punctuation. There is no stemming, synonym list or typo handling, and no word segmentation
for Chinese or Japanese.
