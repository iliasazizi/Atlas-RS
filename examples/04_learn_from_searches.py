"""Teach the index the words shoppers use, and measure the gain on queries it never saw."""
from pathlib import Path

import pandas as pd

from atlas_rs import Atlas

DATA = Path(__file__).parent / "data"
labels = pd.read_csv(DATA / "labels.csv")  # query, product_id, label

# Keep some queries aside for the final measurement.
queries = labels["query"].drop_duplicates().sample(frac=1, random_state=0)
test = labels[labels["query"].isin(queries[:80])]
train = labels[~labels["query"].isin(queries[:80])]

shop = Atlas.build(DATA / "products.csv", offline=True)
print("Before\n", shop.evaluate(test, k=5)[["recall", "low", "high"]].round(3))

report = shop.learn(train, epochs=30, bs=64)
print("\nModel:", report["model"]["reason"])

print("\nAfter\n", shop.evaluate(test, k=5)[["recall", "low", "high"]].round(3))
query = next(q for q in test["query"] if "sneakers" in q)
print(f"\n'sneakers' is not a word in the catalogue, and '{query}' was never trained on:")
print(shop.search(query, k=3)[["id", "title", "missing words"]])
