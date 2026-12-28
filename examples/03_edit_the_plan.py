"""Change what the advisor chose before building."""
from pathlib import Path

from atlas_rs import Atlas, Plan

CSV = Path(__file__).parent / "data/products.csv"

plan = Atlas.advise(CSV, offline=True, currency="EUR")
plan.bm25["brand"] = 4.0           # brand matters more in this shop
plan.embed.remove("description")   # too repetitive to help
plan.filters.remove("in_stock")

# A plan is plain JSON, so it can be reviewed and versioned.
text = plan.model_dump_json(indent=2)
shop = Atlas.build(CSV, plan=Plan.model_validate_json(text))
print(shop.search("corvane lamp", k=2)[["id", "title", "price"]])

# Private columns stay private, even if someone adds one by hand.
plan.filters.append("supplier_cost")
try:
    Atlas.build(CSV, plan=plan)
except ValueError as e:
    print("Refused:", e)
