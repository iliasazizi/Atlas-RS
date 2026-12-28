"""Index a table from a SQL database. SQLite here; use your own SQLAlchemy URL in practice.

Needs: pip install 'atlas-rs[sql]'
"""
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd

from atlas_rs import Atlas

with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "shop.db"
    with sqlite3.connect(path) as db:
        pd.read_csv(Path(__file__).parent / "data/products.csv").to_sql("products", db, index=False)
    db.close()

    url = f"sqlite:///{path}"  # or postgresql://user:password@host/shop
    everything = Atlas.build(url, table="products", offline=True)
    print(everything.search("green backpack", k=2)[["id", "title", "price"]])

    # A query lets you join tables, rename columns or skip rows.
    query = "SELECT id, title, brand, price FROM products WHERE in_stock = 1 AND category = 'Kitchen'"
    kitchen = Atlas.build(url, query=query, offline=True)
    print(kitchen, "\n", kitchen.search("coffee", k=2))
