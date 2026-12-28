"""Build an index from a CSV file, then search and recommend. No download, about 10 seconds."""
from pathlib import Path

from atlas_rs import Atlas

DATA = Path(__file__).parent / "data"

# Atlas picks the search fields, filters and model. supplier_cost is private, so it is left out.
plan = Atlas.advise(DATA / "products.csv", offline=True)
print(plan.summary())

shop = Atlas.build(DATA / "products.csv", plan=plan)
print("\n", shop)

print("\nBlack shoes under 100")
found = shop.search("black running shoes", k=3, filters={"price": {"max": 100}, "in_stock": True})
print(found[["id", "title", "price"]])

print("\nWhy the first result matched")
print(shop.search("waterproof black running shoes", k=1, raw=True)[0]["why"])

print("\nSimilar to P0001")
print(shop.recommend("P0001", k=3)[["id", "title", "price"]])

shop.save("indexes/shop")
print("\nReloaded:", Atlas.load("indexes/shop"))
