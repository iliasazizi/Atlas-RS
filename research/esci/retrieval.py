"""First-stage retrieval on the full catalogue: BM25 vs dense, then ANN under vector compression."""
import argparse
import json
import os
import time
from pathlib import Path

import bm25s
import faiss
import numpy as np

from atlas_rs.datasets.esci import WORK, load, norm_query, product_text
from atlas_rs.metrics import bootstrap_ci, recall_at_k

from .encoder import DIM, VARIANTS, query_table

K = 100


def relevant(j, split):
    r = j[(j.split == split) & (j.esci_label == "E")]
    return r.groupby("qrow").pidx.apply(set)


def bm25_index(p):
    idx = bm25s.BM25(k1=1.2, b=0.75)
    idx.index(bm25s.tokenize(product_text(p).tolist(), stopwords="en", show_progress=False),
              show_progress=False)
    return idx


def bm25_search(idx, texts, k):
    tk = bm25s.tokenize(texts, stopwords="en", show_progress=False)
    return idx.retrieve(tk, k=k, show_progress=False, return_as="tuple").documents


def rrf(a, b, k=K, c=60):
    out = []
    for x, y in zip(a, b):
        s = {}
        for row in (x, y):
            for r, d in enumerate(row):
                s[d] = s.get(d, 0) + 1 / (c + r)
        out.append(sorted(s, key=s.get, reverse=True)[:k])
    return out


def overlap(found, truth):
    return float(np.mean([len(set(a[:K]) & set(b[:K])) / K for a, b in zip(found, truth)]))


def ann_configs():
    """name -> (vector prefix length, bytes per vector, index factory)."""
    ip = faiss.METRIC_INNER_PRODUCT
    sq, pq = faiss.ScalarQuantizer, faiss.IndexHNSWPQ
    return {
        "float32": (DIM, 4 * DIM, lambda d: faiss.IndexHNSWFlat(d, 32, ip)),
        "sq8": (DIM, DIM, lambda d: faiss.IndexHNSWSQ(d, sq.QT_8bit, 32, ip)),
        "sq4": (DIM, DIM // 2, lambda d: faiss.IndexHNSWSQ(d, sq.QT_4bit, 32, ip)),
        # faiss links PQ graphs with symmetric tables that are always L2, so building with inner
        # product yields a badly connected graph. On unit vectors L2 gives the same ranking.
        "pq32": (DIM, 32, lambda d: pq(d, 32, 32, 8, faiss.METRIC_L2)),
        "dim64_float32": (64, 256, lambda d: faiss.IndexHNSWFlat(d, 32, ip)),
        "dim64_sq8": (64, 64, lambda d: faiss.IndexHNSWSQ(d, sq.QT_8bit, 32, ip)),
    }


def prefix(x, d):
    x = np.ascontiguousarray(x[:, :d])
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-9)


def binary_scan(xb, xq, k=K, block=512):
    """Exhaustive float-query x 1-bit-product search (32 bytes per vector)."""
    ix = faiss.IndexFlatIP(xb.shape[1])
    ix.add(np.where(xb > 0, 1, -1).astype("float32"))
    return np.vstack([ix.search(xq[i:i + block], k)[1] for i in range(0, len(xq), block)])


def rerank_full(cand, xb, xq, k=K):
    out = []
    for q, c in zip(xq, cand):
        c = c[c >= 0]
        out.append(c[np.argsort(-(xb[c] @ q))[:k]])
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--variants", nargs="+", default=list(VARIANTS))
    a.add_argument("--queries", type=int, default=2000, help="test queries for the ANN sweep")
    a.add_argument("--only", help="rerun one ANN config and merge it into the saved results")
    a = a.parse_args()
    j, p = load()
    j, q = query_table(j)
    rel = relevant(j, "test")
    res = {"retrieval": {}, "ann": []}

    if a.only:
        res = json.loads(Path("research/esci/results/retrieval.json").read_text())
        res["ann"] = [r for r in res["ann"]
                      if not (r["config"] == a.only and r["variant"] in a.variants)]

    texts = q["query"].map(norm_query)[rel.index].tolist()

    def report(name, found):
        r = recall_at_k([list(x) for x in found], rel.tolist(), K)
        res["retrieval"][name] = bootstrap_ci(r)
        print(name, res["retrieval"][name], flush=True)

    if not a.only:
        bm = bm25_search(bm25_index(p), texts, 1000)
        report("bm25", bm)
    for v in a.variants:
        xb, xq = np.load(WORK / f"prod_{v}.npy"), np.load(WORK / f"query_{v}.npy")[rel.index]
        flat = faiss.IndexFlatIP(DIM)
        flat.add(xb)
        exact = flat.search(xq, K)[1]
        if not a.only:
            report(f"dense_{v}", exact)
        if v == "hard" and not a.only:
            report("hybrid_rrf", rrf(bm[:, :K], exact))
        n = min(a.queries, len(xq))
        qs, truth, rl = xq[:n], exact[:n], rel.tolist()[:n]

        def add(name, nbytes, found, **kw):
            row = dict(variant=v, config=name, bytes=nbytes,
                       overlap_exact=overlap([list(x) for x in found], truth),
                       product_recall=float(recall_at_k([list(x) for x in found], rl, K).mean()), **kw)
            res["ann"].append(row)
            print(row, flush=True)

        if not a.only:
            add("exact", 4 * DIM, truth)
            b = binary_scan(xb, qs, 1000)
            add("binary_scan", DIM // 8, b[:, :K])
            add("binary_scan+rerank1000", DIM // 8, rerank_full(b, xb, qs))
        for name, (d, nbytes, make) in ann_configs().items():
            if a.only and name != a.only:
                continue
            if name.startswith("dim64") and v not in ("hard", "hard_mrl"):
                continue
            ix = make(d)
            ix.hnsw.efConstruction = 200
            x = prefix(xb, d)
            t = time.time()
            if not ix.is_trained:
                ix.train(x[np.random.default_rng(0).choice(len(x), 100_000, replace=False)])
            ix.add(x)
            build = time.time() - t
            for ef in (100, 200, 400, 800):
                ix.hnsw.efSearch = ef
                faiss.cvar.hnsw_stats.reset()
                faiss.omp_set_num_threads(1)
                t = time.time()
                found = ix.search(prefix(qs, d), K)[1]
                ms = 1000 * (time.time() - t) / n
                faiss.omp_set_num_threads(os.cpu_count())
                add(name, nbytes, found, ef=ef, ndis=faiss.cvar.hnsw_stats.ndis / n, ms=ms,
                    build_s=round(build))
    Path("research/esci/results/retrieval.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
