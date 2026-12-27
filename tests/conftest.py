import itertools

import numpy as np
import pandas as pd
import pytest

from atlas_rs.advisor import Constraints, advise
from atlas_rs.engine import Engine
from atlas_rs.profile import profile


@pytest.fixture(scope="session")
def catalogue():
    kinds = {"running shoe": "Shoes", "rain jacket": "Clothing", "coffee grinder": "Kitchen", "desk lamp": "Lighting",
             "usb cable": "Electronics", "yoga mat": "Sport", "water bottle": "Sport", "wool scarf": "Clothing"}
    brands, colors = ["Acme", "Borealis", "Cobalt", "Dune"], ["red", "blue", "black", "green", "white"]
    rng = np.random.default_rng(0)
    rows = []
    for n, (k, b, c, s) in enumerate(itertools.product(kinds, brands, colors, [1, 2, 8])):
        rows.append({
            "productId": f"P{n:04d}", "product_title": f"{b} {k} {c} model {s}", "brand": b, "category": kinds[k],
            "color": c, "description": f"<p>A durable {c} {k} made by {b} for everyday use.</p> It ships quickly and "
            "comes with a two year warranty that covers all the parts and the labor, with free returns.",
            "price": round(float(rng.uniform(5, 200)), 2), "in_stock": bool(rng.random() < 0.8),
            "sku": f"{b[:2].upper()}-{n:05d}", "image_url": f"https://img.example/{n}.jpg",
            "supplier_cost": round(float(rng.uniform(1, 50)), 2), "contact": f"buyer{n}@supplier.example"})
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def engine(catalogue):
    return Engine.build(catalogue, advise(profile(catalogue), Constraints(offline=True)))
