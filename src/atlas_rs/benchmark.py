"""Compare real pretrained models on ESCI, then fine-tune one. Made for a Colab GPU.

All models search the same catalogue: every product judged for the evaluated queries, plus random
others up to `products`. A smaller catalogue is easier, so recall here is not comparable with the
full 482,105-product benchmark.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .atlas import Atlas
from .datasets.esci import load
from .models import HubModel


def dataset(products=100_000, queries=1000, seed=0):
    """(catalogue, test labels, training labels), with test queries never used for training."""
    j, p = load()
    rng = np.random.default_rng(seed)
    test = j[j.split == "test"]
    names = np.sort(test[test.esci_label == "E"]["query"].unique())
    test = test[test["query"].isin(rng.choice(names, min(queries, len(names)), replace=False))]
    keep = test.pidx.unique()
    rest = np.setdiff1d(np.arange(len(p)), keep)
    extra = max(0, min(products - len(keep), len(rest)))
    keep = np.sort(np.r_[keep, rng.choice(rest, extra, replace=False)])
    ids = p.product_id.to_numpy()

    def labels(x):
        return pd.DataFrame({"query": x["query"].to_numpy(), "product_id": ids[x.pidx],
                             "label": (x.esci_label == "E").astype(float).to_numpy()})
    train = j[j.split.isin(["train", "valid"]) & j.pidx.isin(keep)]
    return p.iloc[keep].fillna("").reset_index(drop=True), labels(test), labels(train)


def run(models, finetune=None, products=100_000, queries=1000, max_pairs=60_000, out="pretrained.json", **fit):
    catalogue, test, train = dataset(products, queries)
    print(f"{len(catalogue):,} products, {test['query'].nunique():,} test queries, "
          f"{train['query'].nunique():,} training queries", flush=True)
    res = {"products": len(catalogue), "models": {}}
    some = test["query"].drop_duplicates().head(200)

    def record(name, atlas, **extra):
        r = {f"recall@{k}": atlas.evaluate(test, k).to_dict("index") for k in (10, 100)}
        r["rabitq_overlap"] = {str(k): v for k, v in atlas.quantization(some).items()}
        r["dim"] = atlas.engine.vectors.dim
        res["models"][name] = r | extra
        Path(out).write_text(json.dumps(res, indent=1))  # after each model, so a disconnect loses little
        print(f"\n{name}\n{atlas.evaluate(test, 100).round(4).to_string()}", flush=True)

    t = time.time()
    base = Atlas.build(catalogue, offline=True)
    record("atlas-local, no labels", base, seconds=round(time.time() - t))
    built = {}
    for name in models:
        t = time.time()
        model = HubModel(name) if isinstance(name, str) else name
        atlas = base.with_model(model)
        record(model.name, atlas, seconds=round(time.time() - t))
        if model.name == finetune:
            built[model.name] = atlas
        del atlas, model
        free()
    best = base
    if finetune:
        best = built[finetune]
        t = time.time()
        report = best.learn(train, max_pairs=max_pairs, **fit)
        record(f"{finetune}, after learning", best, seconds=round(time.time() - t), learn=report)
        print(json.dumps(report["model"], indent=1), flush=True)
    return best, res


def free():
    import gc

    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def table(res):
    rows = []
    for name, r in res["models"].items():
        a, b = r["recall@10"], r["recall@100"]
        rows.append({"model": name, "dim": r["dim"],
                     "dense@10": a["dense"]["recall"], "hybrid@10": a["hybrid"]["recall"],
                     "dense@100": b["dense"]["recall"], "hybrid@100": b["hybrid"]["recall"],
                     "hybrid vs BM25@100": f"{b['hybrid']['vs_bm25']:+.3f} [{b['hybrid']['vs_low']:+.3f}, "
                                           f"{b['hybrid']['vs_high']:+.3f}]",
                     "1-bit overlap, no rerank": r["rabitq_overlap"]["100"],
                     "rerank 1000": r["rabitq_overlap"]["1000"], "seconds": r["seconds"]})
    first = next(iter(res["models"].values()))
    print(f"BM25: recall@10 {first['recall@10']['bm25']['recall']:.3f}, "
          f"recall@100 {first['recall@100']['bm25']['recall']:.3f}")
    return pd.DataFrame(rows).set_index("model").round(3)
