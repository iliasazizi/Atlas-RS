"""Generate the sample shop: invented products, search labels and shopping histories.

Shoppers here use words the catalogue lacks ("sneakers" for "running shoes"), so there is
something to learn. It is made up to show the features, not to measure quality.
"""
import csv
import random
from pathlib import Path

KINDS = [  # product, category, price range, other words shoppers use, bought with
    ("running shoes", "Shoes", (45, 160), ["sneakers", "trainers"], "sports socks"),
    ("hiking boots", "Shoes", (80, 220), ["trekking footwear"], "backpack"),
    ("sports socks", "Clothing", (6, 20), ["athletic hosiery"], "running shoes"),
    ("rain jacket", "Clothing", (50, 190), ["anorak", "waterproof coat"], "hiking boots"),
    ("wool scarf", "Clothing", (15, 60), ["muffler"], "rain jacket"),
    ("backpack", "Bags", (35, 150), ["rucksack"], "water bottle"),
    ("water bottle", "Outdoor", (10, 40), ["canteen", "flask"], "backpack"),
    ("yoga mat", "Sport", (18, 80), ["pilates pad"], "water bottle"),
    ("desk lamp", "Lighting", (20, 95), ["reading light"], "office chair"),
    ("office chair", "Furniture", (90, 420), ["swivel seat"], "desk lamp"),
    ("coffee grinder", "Kitchen", (25, 180), ["burr mill"], "espresso cups"),
    ("espresso cups", "Kitchen", (12, 50), ["demitasse set"], "coffee grinder"),
]
BRANDS = ["Alderway", "Brightfen", "Corvane", "Dunmora", "Eskelle"]
COLORS = ["black", "blue", "green", "grey", "red"]


def main(out=Path(__file__).parent, seed=7):
    rng = random.Random(seed)
    products, labels = [], []
    for kind, category, (low, high), slang, _ in KINDS:
        for brand in BRANDS:
            for color in COLORS:
                pid = f"P{len(products) + 1:04d}"
                products.append({
                    "id": pid, "title": f"{brand} {kind}, {color}", "brand": brand, "category": category,
                    "color": color,
                    "description": f"{color.capitalize()} {kind} by {brand}. "
                                   + rng.choice(["Light and durable.", "Made for daily use.", "Our best seller."]),
                    "price": round(rng.uniform(low, high), 2), "in_stock": rng.random() < 0.85,
                    "supplier_cost": round(rng.uniform(low, high) * 0.4, 2)})
                for word in slang:
                    labels.append({"query": f"{color} {word} {brand}".lower(), "product_id": pid, "label": 1})
    by_kind = {k[0]: products[i * 25:(i + 1) * 25] for i, k in enumerate(KINDS)}
    events = []
    for user in range(300):
        kind = rng.choice(KINDS)
        for t, k in enumerate([kind[0], kind[4]]):
            events.append({"user_id": f"U{user:03d}", "product_id": rng.choice(by_kind[k])["id"], "timestamp": t})
    for name, rows in (("products", products), ("labels", labels), ("events", events)):
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
