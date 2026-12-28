"""Write the browser bundle next to index.html, then serve the page.

    python examples/browser/export.py
    python -m http.server --directory examples/browser 8080     # open http://localhost:8080
"""
from pathlib import Path

from atlas_rs import Atlas

HERE = Path(__file__).parent
CSV = HERE.parent / "data/products.csv"

# These titles already hold the brand and color. Embedding both again would make "similar" mean
# "same brand and color", so only the title and category are used.
plan = Atlas.advise(CSV, offline=True)
plan.embed = ["title", "category"]
shop = Atlas.build(CSV, plan=plan)
print(shop.export_browser(HERE / "atlas", fields=["brand", "color"]))
