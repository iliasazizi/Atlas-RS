import faiss
import numpy as np

from research.esci.retrieval import ann_configs, overlap, prefix, rerank_full


def test_every_graph_config_is_navigable():
    """Each compressed graph must find what an exhaustive scan of its own codes would find."""
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(50, 256))
    x = prefix((centers[rng.integers(50, size=6000)] + rng.normal(size=(6000, 256))).astype("float32"), 256)
    q = prefix((centers[rng.integers(50, size=50)] + rng.normal(size=(50, 256))).astype("float32"), 256)
    for name, (d, _, make) in ann_configs().items():
        ix = make(d)
        ix.hnsw.efConstruction = 100
        if not ix.is_trained:
            ix.train(prefix(x, d))
        ix.add(prefix(x, d))
        ix.hnsw.efSearch = 800
        found = ix.search(prefix(q, d), 100)[1]
        truth = ix.storage.search(prefix(q, d), 100)[1]
        assert overlap([list(r) for r in found], truth) > 0.9, name


def test_rerank_restores_exact_order():
    x = prefix(np.random.default_rng(1).normal(size=(200, 16)).astype("float32"), 16)
    flat = faiss.IndexFlatIP(16)
    flat.add(x)
    cand = np.tile(np.arange(200), (3, 1))
    assert np.array_equal(np.array(rerank_full(cand, x, x[:3], 10)), flat.search(x[:3], 10)[1])
