"""1-bit RaBitQ search with full-precision reranking.

Vectors are unit length, so L2 and inner product rank alike; L2 is used because it is what faiss
trains its codes for. faiss does not rotate for you, hence the explicit random rotation.
"""
from pathlib import Path

import faiss
import numpy as np


def normalize(x):
    x = np.ascontiguousarray(x, dtype="float32")
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-9)


class RaBitQ:
    def __init__(self, index, rotation, full):
        self.index, self.rotation, self.full = index, rotation, full

    @classmethod
    def build(cls, x, kind="rabitq-flat", seed=0, chunk=50_000):
        """`x` may be float16. Rows are normalized and rotated chunk by chunk to keep memory flat."""
        n, d = x.shape
        q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(d, d)))
        rotation = q.astype("float32")
        full = x if x.dtype == np.float16 else np.empty((n, d), "float16")
        for i in range(0, n, chunk):
            full[i:i + chunk] = normalize(x[i:i + chunk])

        def rotated(rows):
            return full[rows].astype("float32") @ rotation

        sample = np.random.default_rng(seed).permutation(n)
        if kind == "rabitq-ivf":
            nlist = int(np.clip(4 * np.sqrt(n), 1, n // 39 or 1))
            index = faiss.index_factory(d, f"IVF{nlist},RaBitQ", faiss.METRIC_L2)
            index.train(rotated(np.sort(sample[:max(40 * nlist, 20_000)])))
            index.nprobe = max(1, nlist // 16)
        else:
            index = faiss.IndexRaBitQFastScan(d, faiss.METRIC_L2)
            index.train(rotated(np.sort(sample[:200_000])))
        for i in range(0, n, chunk):
            index.add(rotated(slice(i, i + chunk)))
        return cls(index, rotation, full)

    @property
    def dim(self):
        return self.full.shape[1]

    def __len__(self):
        return len(self.full)

    def vectors(self, ids):
        return np.asarray(self.full[ids], dtype="float32")

    def exact(self, q, ids, k):
        """Best k of `ids` by full-precision cosine."""
        s = self.vectors(ids) @ q
        top = np.argsort(-s)[:k]
        return np.asarray(ids)[top], s[top]

    def search(self, q, k, rerank=10, allowed=None, brute=20000):
        """Top k ids and cosines. `allowed` is a boolean mask over items, honored exactly."""
        q = normalize(np.asarray(q)[None])[0]
        if allowed is not None:
            ids = np.flatnonzero(allowed)
            if len(ids) <= brute:
                return self.exact(q, ids, k) if len(ids) else (ids, np.zeros(0, "float32"))
        want = min(max(k * rerank, 100), len(self))
        fetch = want
        while True:
            c = self.index.search((q @ self.rotation)[None], fetch)[1][0]
            c = c[c >= 0]
            if allowed is not None:
                c = c[allowed[c]]
            if allowed is None or len(c) >= want:
                return self.exact(q, c[:want], k)
            if fetch >= len(self):  # clusters that were not probed can hide allowed items
                return self.exact(q, np.flatnonzero(allowed), k)
            fetch = min(fetch * 4, len(self))

    def save(self, path):
        path = Path(path)
        faiss.write_index(self.index, str(path / "rabitq.faiss"))
        np.save(path / "rotation.npy", self.rotation)
        np.save(path / "vectors.npy", self.full)

    @classmethod
    def load(cls, path):
        path = Path(path)
        return cls(faiss.read_index(str(path / "rabitq.faiss")), np.load(path / "rotation.npy"),
                   np.load(path / "vectors.npy", mmap_mode="r"))
