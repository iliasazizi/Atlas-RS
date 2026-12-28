"""Atlas RS on 482,105 real Amazon products, scored on ESCI test queries nothing was tuned on.

Run `make data` first (see docs/benchmarks.md). Writes results/atlas.json.
"""
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from atlas_rs.advisor import Constraints, advise
from atlas_rs.browser import export
from atlas_rs.datasets.esci import load
from atlas_rs.engine import Engine, trim
from atlas_rs.finetune import learn, recall
from atlas_rs.lexical import BM25F
from atlas_rs.metrics import bootstrap_ci
from atlas_rs.profile import profile

K, N = 100, 2000


def sample_queries(j):
    test = j[(j.split == "test") & (j.esci_label == "E")].groupby("query").pidx.apply(set)
    return test.sample(N, random_state=0)


def one_field_baseline():
    """All text in a single BM25 field, the usual quick setup."""
    j, p = load()
    p = p.fillna("")
    one = BM25F.build({"all": (" ".join(r) for r in zip(p.title, p.brand, p.color, p.bullet_point))})
    test = sample_queries(j)
    found = [np.argsort(-one.scores(q, {"all": 1.0}), kind="stable")[:K].copy() for q in test.index]
    np.save("work/one_field.npy", recall(found, test, K))


def main():
    subprocess.run([sys.executable, __file__, "--baseline"], check=True)  # its memory is freed on exit
    j, p = load()
    p = p.fillna("")
    t = time.time()
    prof = profile(p)
    plan = advise(prof, Constraints(offline=True, labeled_queries=18800))
    res = {"profile_seconds": round(time.time() - t, 1), "plan": json.loads(plan.model_dump_json()), "recall@100": {}}
    test = sample_queries(j)
    runs = {}

    def score(name, search, base=None):
        t = time.time()
        found = [search(q) for q in test.index]
        runs[name] = recall(found, test, K)
        row = {"recall": bootstrap_ci(runs[name]), "ms_per_query": round(1000 * (time.time() - t) / N, 1)}
        if base:
            row["difference"] = {"to": base, "ci": bootstrap_ci(runs[name] - runs[base])}
        res["recall@100"][name] = row
        print(name, row, flush=True)

    saved = Path("work/atlas_base")
    if "--reuse" not in sys.argv:
        t = time.time()
        Engine.build(p, plan).save(saved)
        build = {"seconds": round(time.time() - t),
                 "peak_memory_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)}
        Path("work/build.json").write_text(json.dumps(build))
        trim()
    e = Engine.load(saved)
    res["build"] = json.loads(Path("work/build.json").read_text())
    print("built", res["build"], flush=True)

    def title_only(q):
        s = e.bm25.scores(q, {plan.title_field: 1.0})
        return np.argsort(-s, kind="stable")[:K].copy()

    def hybrid(q):
        return [e.row[r["id"]] for r in e.search(q, K)]

    score("BM25, title only", title_only)
    name = "BM25, all text in one field"
    runs[name] = np.load("work/one_field.npy")
    res["recall@100"][name] = {"recall": bootstrap_ci(runs[name])}
    print(name, res["recall@100"][name], flush=True)
    score("BM25, advised fields", lambda q: e.lexical(q, K), "BM25, all text in one field")
    score("dense, no labels", lambda q: e.semantic(q, K)[0])
    score("hybrid, no labels", hybrid, "BM25, advised fields")

    labels = j[j.split.isin(["train", "valid"])]
    labels = pd.DataFrame({"query": labels["query"], "product_id": p.product_id.to_numpy()[labels.pidx],
                           "label": (labels.esci_label == "E").astype(float)})
    t = time.time()
    res["learn"] = learn(e, labels)
    res["learn_seconds"] = round(time.time() - t)
    print(res["learn"], flush=True)
    score("BM25, tuned fields", lambda q: e.lexical(q, K), "BM25, advised fields")
    score("dense, fine-tuned", lambda q: e.semantic(q, K)[0], "dense, no labels")
    score("hybrid, after learning", hybrid, "hybrid, no labels")

    e.save("work/atlas_esci")
    d = Path("work/atlas_esci")
    n = len(p)
    def size(*names):
        return round(sum(f.stat().st_size for x in names for f in ([d / x] if (d / x).is_file() else
                                                                   (d / x).rglob("*"))) / n, 1)

    res["bytes_per_product"] = {"1-bit codes": size("rabitq.faiss"),
                                "float16 vectors for reranking": size("vectors.npy"),
                                "text index": size("bm25"),
                                "float32 vectors, not stored": 4 * e.vectors.dim}
    q = e.model.encode(list(test.index[:500]), query=True)
    full = e.vectors.vectors(slice(None))
    ex = [set(np.argpartition(-(full @ v), K)[:K]) for v in q[:200]]
    del full
    res["rabitq_overlap_with_exact"] = {}
    for f in (1, 2, 5, 10):
        t = time.time()
        got = [set(e.vectors.search(v, K, rerank=f)[0]) for v in q[:200]]
        res["rabitq_overlap_with_exact"][f] = {"overlap": float(np.mean([len(a & b) / K for a, b in zip(got, ex)])),
                                               "ms": round(1000 * (time.time() - t) / 200, 2)}
    res["client_bundle_50k"] = export(e, "work/client", max_items=50_000)
    res["peak_memory_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)
    Path("results/atlas.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("build", "learn_seconds", "bytes_per_product",
                                          "rabitq_overlap_with_exact", "client_bundle_50k")}))


if __name__ == "__main__":
    one_field_baseline() if "--baseline" in sys.argv else main()
