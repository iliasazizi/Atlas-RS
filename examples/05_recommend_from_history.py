"""Combine similar products with what people buy together."""
from pathlib import Path

import pandas as pd

from atlas_rs import Atlas

DATA = Path(__file__).parent / "data"
shop = Atlas.build(DATA / "products.csv", offline=True)

grinder = shop.search("coffee grinder", k=1).id[0]
print("Content only: more of the same\n", shop.recommend(grinder, k=4).title.to_string(index=False))

shop.learn_events(pd.read_csv(DATA / "events.csv"))  # user_id, product_id, timestamp
print("\nWith histories: things that go with it\n", shop.recommend(grinder, k=6).title.to_string(index=False))

print("\nFor a whole history, in one category")
print(shop.recommend([grinder, "P0001"], k=3, filters={"category": "Shoes"})[["id", "title", "price"]])
