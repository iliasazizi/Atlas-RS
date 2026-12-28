"""Per-query ranking metrics and paired bootstrap intervals (queries are the sampling unit)."""
import numpy as np


def dcg(gains):
    return float((gains / np.log2(np.arange(2, len(gains) + 2))).sum())


def ndcg_per_query(scores, gains, ptr, k=None):
    """nDCG of each query's judged list. Queries with no positive gain are returned as NaN."""
    out = np.full(len(ptr) - 1, np.nan)
    for i, (a, b) in enumerate(zip(ptr[:-1], ptr[1:])):
        g = gains[a:b]
        ideal = dcg(np.sort(g)[::-1][:k])
        if ideal > 0:
            out[i] = dcg(g[np.argsort(-scores[a:b], kind="stable")][:k]) / ideal
    return out


def bootstrap_ci(values, n=2000, seed=0):
    v = np.asarray(values)[~np.isnan(values)]
    rng = np.random.default_rng(seed)
    means = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)])
    return float(v.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def recall_at_k(retrieved, relevant, k):
    """Mean over queries of |top-k ∩ relevant| / min(k, |relevant|)."""
    r = [len(set(row[:k]) & rel) / min(k, len(rel)) for row, rel in zip(retrieved, relevant) if rel]
    return np.array(r)
