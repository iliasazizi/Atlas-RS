"""BM25F: one relevance score over several weighted fields.

Weighted, length-normalized term counts are added across fields before saturation. Adding separate
per-field BM25 scores instead would reward a product for repeating the same word in every field.
Weights apply at query time, so they can be tuned without rebuilding the index.
"""
import json
import re
from array import array
from pathlib import Path

import numpy as np

TOKEN = re.compile(r"\w+")  # keeps one-character tokens such as "8" or "M", which matter for sizes


def tokenize(text):
    return TOKEN.findall(text.lower())


class BM25F:
    def __init__(self, vocab, fields, n, k1=1.2, b=0.75):
        self.vocab, self.fields, self.n, self.k1, self.b = vocab, fields, n, k1, b
        self._norm = {}
        for f, (_, _, _, length) in fields.items():
            mean = max(float(length.mean()), 1e-9)
            self._norm[f] = 1 / (1 - b + b * length / mean).astype("float32")

    @classmethod
    def build(cls, texts, **kw):
        """`texts` maps each field to one string per item: any iterable, or a function returning one.

        Functions are called one field at a time, so only one field's text is in memory.
        """
        vocab, fields, n = {}, {}, 0
        for f, rows in texts.items():
            terms, docs, tfs, length = array("i"), array("i"), array("H"), array("f")
            for i, text in enumerate(rows() if callable(rows) else rows):
                tokens = tokenize(text)
                length.append(len(tokens))
                count = {}
                for t in tokens:
                    count[t] = count.get(t, 0) + 1
                for t, c in count.items():
                    terms.append(vocab.setdefault(t, len(vocab)))
                    docs.append(i)
                    tfs.append(min(c, 65535))
            if fields and len(length) != n:
                raise ValueError(f"field '{f}' has {len(length)} rows, expected {n}")
            n, length = len(length), np.array(length, "float32")
            terms = np.frombuffer(terms, "int32") if len(terms) else np.zeros(0, "int32")
            order = np.argsort(terms, kind="stable")
            start = np.r_[0, np.cumsum(np.bincount(terms, minlength=len(vocab)))].astype("int64")
            docs = np.frombuffer(docs, "int32")[order] if len(docs) else np.zeros(0, "int32")
            tfs = np.frombuffer(tfs, "uint16")[order] if len(tfs) else np.zeros(0, "uint16")
            fields[f] = (start, docs, tfs, length)
        return cls(vocab, fields, n, **kw)

    def postings(self, f, t):
        start, docs, tfs, _ = self.fields[f]
        if t + 1 >= len(start):  # the term first appeared in a later field
            return docs[:0], tfs[:0]
        return docs[start[t]:start[t + 1]], tfs[start[t]:start[t + 1]]

    def scores(self, query, weights):
        """Score of every item, as a float32 array."""
        total = np.zeros(self.n, "float32")
        used = {f: w for f, w in weights.items() if w > 0}
        for token in dict.fromkeys(tokenize(query)):
            t = self.vocab.get(token)
            if t is None:
                continue
            parts = [(d, w * c * self._norm[f][d]) for f, w in used.items()
                     for d, c in [self.postings(f, t)] if len(d)]
            if not parts:
                continue
            if sum(len(d) for d, _ in parts) > self.n // 20:  # frequent term: accumulate over all items
                acc = np.zeros(self.n, "float32")
                for d, c in parts:
                    acc[d] += c
                total += self.idf(np.count_nonzero(acc)) * acc / (acc + self.k1)
            else:
                docs, where = np.unique(np.concatenate([d for d, _ in parts]), return_inverse=True)
                acc = np.bincount(where, np.concatenate([c for _, c in parts])).astype("float32")
                total[docs] += self.idf(len(docs)) * acc / (acc + self.k1)
        return total

    def idf(self, df):
        return np.float32((self.k1 + 1) * np.log1p((self.n - df + 0.5) / (df + 0.5)))

    def parts(self, query, items):
        """(idf per term, counts [term, field, item]) so many weightings can be scored cheaply."""
        idf, counts = [], []
        for token in dict.fromkeys(tokenize(query)):
            t = self.vocab.get(token)
            if t is None:
                continue
            row, seen = np.zeros((len(self.fields), len(items)), "float32"), []
            for i, f in enumerate(self.fields):
                d, c = self.postings(f, t)
                seen.append(d)
                if len(d):
                    at = np.minimum(np.searchsorted(d, items), len(d) - 1)
                    row[i] = np.where(d[at] == items, c[at] * self._norm[f][items], 0)
            idf.append(self.idf(len(np.unique(np.concatenate(seen)))))
            counts.append(row)
        if not idf:
            return np.zeros(0, "float32"), np.zeros((0, len(self.fields), len(items)), "float32")
        return np.array(idf), np.stack(counts)

    def combine(self, parts, weights):
        idf, counts = parts
        acc = np.einsum("f,tfd->td", np.asarray(weights, "float32"), counts)
        return idf @ (acc / (acc + self.k1))

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        words = sorted(self.vocab, key=self.vocab.get)
        (path / "bm25f.json").write_text(json.dumps({"fields": list(self.fields), "n": self.n, "k1": self.k1,
                                                     "b": self.b, "vocab": words}, ensure_ascii=False), "utf-8")
        for i, parts in enumerate(self.fields.values()):
            for name, x in zip(("start", "docs", "tfs", "length"), parts):
                np.save(path / f"{i}_{name}.npy", x)

    @classmethod
    def load(cls, path):
        path = Path(path)
        m = json.loads((path / "bm25f.json").read_text("utf-8"))
        fields = {f: tuple(np.load(path / f"{i}_{x}.npy", mmap_mode="r") for x in ("start", "docs", "tfs", "length"))
                  for i, f in enumerate(m["fields"])}
        return cls({w: i for i, w in enumerate(m["vocab"])}, fields, m["n"], m["k1"], m["b"])
