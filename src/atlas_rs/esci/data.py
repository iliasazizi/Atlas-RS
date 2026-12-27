"""ESCI task-1 (query-product ranking) preparation, with a query-disjoint validation split."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

# Gains used by the KDD Cup 2022 ranking task.
GAIN = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
WORK = Path("work")


def norm_query(q):
    return " ".join(str(q).lower().split())


def in_valid(q, percent=10):
    return int(hashlib.md5(norm_query(q).encode()).hexdigest(), 16) % 100 < percent


def prepare(raw, locale="us", work=WORK):
    raw, work = Path(raw), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    ex = pd.read_parquet(
        raw / "examples.parquet",
        columns=["query", "query_id", "product_id", "product_locale", "esci_label",
                 "small_version", "split"],
    )
    ex = ex[(ex.product_locale == locale) & (ex.small_version == 1)].copy()
    ids = pd.Index(ex.product_id.unique()).sort_values()
    cols = ["product_id", "product_title", "product_brand", "product_color",
            "product_bullet_point", "product_locale"]
    table = ds.dataset(raw / "products.parquet").to_table(
        columns=cols, filter=ds.field("product_locale") == locale
    )
    prod = table.to_pandas().set_index("product_id").reindex(ids).fillna("")
    prod.columns = [c.replace("product_", "") for c in prod.columns]
    ex["pidx"] = ids.get_indexer(ex.product_id)
    ex["gain"] = ex.esci_label.map(GAIN).astype("float32")

    # A query string may carry two ids, one in each split: such train queries are dropped.
    key = ex["query"].map(norm_query)
    test_keys = set(key[ex.split == "test"])
    leaked = (ex.split == "train") & key.isin(test_keys)
    n_leaked = int(ex.query_id[leaked].nunique())
    ex = ex[~leaked].copy()
    valid = (ex.split == "train") & ex["query"].map(in_valid)
    ex.loc[valid, "split"] = "valid"

    ex = ex.sort_values(["query_id", "pidx"]).reset_index(drop=True)
    ex = ex[["query_id", "query", "pidx", "esci_label", "gain", "split"]]
    ex.to_parquet(work / "judgments.parquet")
    prod.drop(columns="locale").reset_index(names="product_id").to_parquet(work / "products.parquet")
    test_p, train_p = (set(ex.pidx[ex.split == s]) for s in ("test", "train"))
    stats = {
        "locale": locale, "products": len(prod), "train_queries_dropped_as_leaks": n_leaked,
        "queries": ex.groupby("split").query_id.nunique().to_dict(),
        "judgments": ex.split.value_counts().to_dict(),
        "test_products_seen_in_train": round(len(test_p & train_p) / len(test_p), 4),
    }
    Path("results/esci").mkdir(parents=True, exist_ok=True)
    Path("results/esci/data.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


def load(work=WORK):
    work = Path(work)
    return pd.read_parquet(work / "judgments.parquet"), pd.read_parquet(work / "products.parquet")


def product_text(p, bullets=False):
    t = p.title + " " + p.brand + " " + p.color
    return (t + " " + p.bullet_point.str.slice(0, 600)) if bullets else t


def group_ptr(query_ids):
    """Start offsets of each query's contiguous block, with the total length appended."""
    q = np.asarray(query_ids)
    return np.r_[0, np.flatnonzero(q[1:] != q[:-1]) + 1, len(q)]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--raw", default="raw")
    a.add_argument("--locale", default="us", choices=["us", "es", "jp"])
    a = a.parse_args()
    prepare(a.raw, a.locale)
