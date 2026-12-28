# Models and learning

## Choose a model

```python
shop = Atlas.build("products.csv", model="BAAI/bge-small-en-v1.5")   # any sentence-transformers model or folder
shop = Atlas.build("products.csv", offline=True)                     # the local model
```

Pretrained models need the `hub` extra. Query and product prefixes are added for the E5, BGE small English and
Qwen3-Embedding families; other models get none.

## Labels

Labels are searches with a known good product: clicks, purchases, or human judgments.

| Column | |
|---|---|
| `query` | what was searched |
| `product_id` | a product shown for it |
| `label` | from 0 (bad) to 1 (good); optional, 1 by default |

Bad results are useful too: they become hard negatives in training. Clicks favor whatever was shown first, so treat them as
noisy.

## Measure

```python
shop.evaluate(test_labels, k=10)
```

This returns recall@k for BM25, embeddings and hybrid, with 95% bootstrap intervals and the paired difference to BM25.
Keep a set of queries that you never pass to `learn`. Products without a label count as misses, so absolute values are
usually too low; compare settings instead.

## Compare models

```python
for name in ["BAAI/bge-small-en-v1.5", "intfloat/multilingual-e5-small"]:
    print(name, shop.with_model(name).evaluate(test_labels, k=10))
```

`with_model` keeps the text index and recomputes only the vectors.

## Learn

```python
report = shop.learn(train_labels)
shop.save("indexes/shop")
```

A fifth of the queries is held out. In order, `learn`:

1. **tunes the BM25 field weights**, kept if held-out recall does not drop;
2. **fine-tunes a copy of the model**, kept only if the 95% interval of its gain is above zero;
3. **balances BM25 and embeddings** on held-out queries, since a model looks unrealistically good on the queries it was
   trained on.

It changes `shop` in place and returns what it did and why. Fine-tuning needs at least 50 training queries, and usually far
more. Use `learn(labels, model=False)` to tune weights only. Other arguments such as `epochs`, `bs` and `lr` go to training.

!!! warning "Recommendations use the same model"
    Fine-tuning for search can make similar items worse. Check them after `learn`, or keep a
    [separate index](recommendations.md#if-similar-looks-wrong).

The report's numbers come from the queries used to make these choices, so they are slightly optimistic. Use `evaluate` on
your own test set for the final figure.
