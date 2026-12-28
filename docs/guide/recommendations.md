# Recommendations

```python
shop.recommend("P0001")                                          # similar products
shop.recommend(["P0001", "P0130"], filters={"in_stock": True})   # for a history, oldest first
```

A history becomes a weighted average of its product vectors: a product five steps back counts half as much as the latest.
Products already in the history are left out.

## If "similar" looks wrong

- **Same brand and color, but another kind of product.** This happens when titles already contain the brand and color and
  those columns are embedded too. Set `plan.embed = ["title", "category"]` and rebuild. In the sample shop, this raised
  the share of similar items of the same product type from 53% to 100%.
- **Worse after `learn`.** Fine-tuning optimizes search, which can pull apart products that people consider alike. In the
  sample shop it ruined similarity. If you fine-tune, keep a second index without fine-tuning for recommendations.

## Add shopping histories

Similarity alone suggests more of the same. With histories, Atlas also suggests what goes together:

```python
shop.learn_events(events)   # user_id, product_id, and optionally timestamp
shop.save("indexes/shop")
```

It counts how often two products share a user, corrects for popularity, and merges that ranking with similarity. New
events replace the old ones. User ids are used for counting and are not stored in the index.

!!! note
    This part is tested on invented histories only. Measure it on real ones, for example by hiding each user's last
    product and checking whether it is recommended.
