"""The search and recommendation engine built from a plan."""
import ctypes
import gc
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .advisor import Plan
from .lexical import BM25F, tokenize
from .models import HubModel, load_model, pretrain_local
from .profile import to_text
from .vectors import RaBitQ, normalize

TAG = re.compile(r"<[^>]+>")
DEPTH = 1000


def clean(s):
    return to_text(s).str.replace(TAG, " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()


def clean_one(v):
    if isinstance(v, str):
        return " ".join(TAG.sub(" ", v).split())
    return clean(pd.Series([v]))[0]


def document(items, fields):
    """Text given to the embedding model, most specific fields first, long fields shortened."""
    parts = [clean(items[f]).str.slice(0, 600) for f in fields]
    out = parts[0]
    for p in parts[1:]:
        out = out + " " + p
    return out.tolist()


def trim():
    """Give freed memory back to the system; glibc otherwise keeps gigabytes after text indexing."""
    gc.collect()
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except (AttributeError, OSError, TypeError):
        pass  # not glibc


def embed_all(model, docs, chunk=20_000):
    """Encode in chunks into one float16 array."""
    out = None
    for i in range(0, len(docs), chunk):
        x = np.asarray(model.encode(docs[i:i + chunk]))
        if out is None:
            out = np.empty((len(docs), x.shape[1]), "float16")
        out[i:i + chunk] = x
    return out


class Engine:
    def __init__(self, plan, items, bm25, vectors, model, covisit=None):
        self.plan, self.items, self.bm25, self.vectors, self.model = plan, items, bm25, vectors, model
        self.covisit = covisit or {}
        self.ids = items["_id"].tolist()
        self.row = {v: i for i, v in enumerate(self.ids)}
        self._cols = {}

    # ---- build and persist ----

    @classmethod
    def build(cls, df, plan: Plan, model=None):
        """`model` overrides the plan's, for instance with an already fine-tuned one."""
        keep = {plan.title_field, *plan.bm25, *plan.embed, *plan.filters, *plan.display}
        keep |= {f for f in (plan.price_field, plan.id_field) if f}
        items = df[[c for c in df.columns if c in keep]].copy()  # nothing else reaches the index files
        ids = to_text(df[plan.id_field]) if plan.id_field else pd.Series(range(len(df))).map(str)
        items.insert(0, "_id", ids.to_numpy())
        if items["_id"].duplicated().any() or (items["_id"] == "").any():
            raise ValueError(f"id column '{plan.id_field}' has empty or repeated values")
        bm25 = BM25F.build({f: (lambda f=f: clean(items[f])) for f in plan.bm25})
        trim()
        docs = document(items, plan.embed)
        if model is None:
            model = (pretrain_local(clean(items[plan.title_field]).tolist(), docs)
                     if plan.model == "atlas-local" else HubModel(plan.model))
        return cls(plan, items, bm25, RaBitQ.build(embed_all(model, docs), plan.index), model)

    def save(self, path):
        """Write next to the target and swap, so a crash never leaves a half-written index."""
        path = Path(path)
        tmp = path.with_name(path.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        (tmp / "plan.json").write_text(self.plan.model_dump_json(indent=2))
        (tmp / "covisit.json").write_text(json.dumps(self.covisit))
        items = self.items.copy()
        for c in items.columns:  # lists or mixed types cannot be written to one parquet column
            if items[c].dtype == object:
                items[c] = to_text(items[c])
        items.to_parquet(tmp / "items.parquet")
        self.bm25.save(tmp / "bm25")
        self.vectors.save(tmp)
        self.model.save(tmp / "model")
        if path.exists():
            old = path.with_name(path.name + ".old")
            shutil.rmtree(old, ignore_errors=True)
            path.rename(old)
            tmp.rename(path)
            shutil.rmtree(old, ignore_errors=True)
        else:
            tmp.rename(path)

    @classmethod
    def load(cls, path):
        path = Path(path)
        plan = Plan.model_validate_json((path / "plan.json").read_text())
        return cls(plan, pd.read_parquet(path / "items.parquet"), BM25F.load(path / "bm25"), RaBitQ.load(path),
                   load_model(path / "model"), json.loads((path / "covisit.json").read_text()))

    # ---- filters ----

    def _column(self, f):
        if f not in self._cols:
            s = self.items[f]
            number = pd.to_numeric(to_text(s), errors="coerce")
            self._cols[f] = (number.to_numpy(), clean(s).str.lower().to_numpy())
        return self._cols[f]

    def mask(self, filters):
        """{field: value | [values] | {"min": x, "max": y}} -> boolean mask, or None without filters."""
        if not filters:
            return None
        m = np.ones(len(self.items), dtype=bool)
        for f, want in filters.items():
            if f not in self.plan.filters:
                raise ValueError(f"cannot filter on '{f}'; available filters: {', '.join(self.plan.filters)}")
            number, text = self._column(f)
            if isinstance(want, dict):
                if not want or set(want) - {"min", "max"}:
                    raise ValueError(f"a range filter on '{f}' takes 'min' and/or 'max'")
                if np.isnan(number).all():
                    raise ValueError(f"'{f}' is not numeric, so it cannot take a range")
                with np.errstate(invalid="ignore"):
                    if want.get("min") is not None:
                        m &= number >= float(want["min"])
                    if want.get("max") is not None:
                        m &= number <= float(want["max"])
            else:
                values = want if isinstance(want, (list, tuple)) else [want]
                m &= np.isin(text, [str(v).strip().lower() for v in values])
        return m

    def facets(self, limit=20):
        out = {}
        for f in self.plan.filters:
            number, text = self._column(f)
            if np.isfinite(number).mean() > 0.5 and len(np.unique(number[np.isfinite(number)])) > 2:
                out[f] = {"type": "range", "min": float(np.nanmin(number)), "max": float(np.nanmax(number))}
            else:
                v = pd.Series(clean(self.items[f])).loc[lambda s: s != ""].value_counts()
                out[f] = {"type": "values", "values": v.head(limit).index.tolist(), "distinct": len(v)}
        return out

    # ---- search ----

    def lexical(self, query, k, allowed=None):
        total = self.bm25.scores(query, self.plan.bm25)
        if allowed is not None:
            total[~allowed] = 0
        k = min(k, len(total))
        top = np.argpartition(-total, k - 1)[:k]
        top = top[np.argsort(-total[top], kind="stable")]
        return top[total[top] > 0]

    def semantic(self, query, k, allowed=None):
        return self.vectors.search(self.model.encode([query], query=True)[0], k, self.plan.rerank_factor, allowed)

    def search(self, query, k=10, filters=None, mode="hybrid", offset=0):
        if mode not in ("hybrid", "bm25", "dense"):
            raise ValueError("mode must be hybrid, bm25 or dense")
        if not query.strip():
            raise ValueError("the query is empty")
        allowed = self.mask(filters)
        order, ranks = self._ranked(query, offset + k, allowed, mode)
        return [self.result(i, query=query, rank=ranks[i]) for i in order[offset:offset + k]]

    def rank(self, query, k, mode="hybrid"):
        """Row numbers only, for evaluation."""
        return self._ranked(query, k, None, mode)[0][:k]

    def _ranked(self, query, n, allowed, mode):
        depth = min(max(200, 2 * n), DEPTH)
        lists = []
        if mode != "dense":
            lists.append(("bm25", 1.0, self.lexical(query, depth, allowed)))
        if mode != "bm25":
            lists.append(("dense", self.plan.dense_weight, self.semantic(query, depth, allowed)[0]))
        return fuse(lists)

    def result(self, i, query=None, rank=None, **extra):
        r = self.items.iloc[i]
        out = {"id": r["_id"], "title": clean_one(r[self.plan.title_field])}
        if self.plan.price_field and pd.notna(r[self.plan.price_field]):
            out["price"], out["currency"] = float(r[self.plan.price_field]), self.plan.currency
        out["attributes"] = {f: plain(r[f]) for f in dict.fromkeys([*self.plan.filters, *self.plan.display])
                             if f != self.plan.price_field and plain(r[f]) not in (None, "")}
        if query is not None:
            q = set(tokenize(query))
            found = {f: sorted(q & set(tokenize(clean_one(r[f])))) for f in self.plan.bm25}
            hit = set().union(*found.values())
            out["why"] = {"matched": {f: t for f, t in found.items() if t}, "missing": sorted(q - hit),
                          "ranks": rank}
        return out | extra

    # ---- recommendation ----

    def rows(self, ids):
        missing = [i for i in ids if str(i) not in self.row]
        if missing:
            raise KeyError(f"unknown product ids: {', '.join(map(str, missing[:5]))}")
        return [self.row[str(i)] for i in ids]

    def similar(self, product_id, k=10, filters=None):
        return self.recommend([product_id], k, filters)

    def recommend(self, liked, k=10, filters=None, half_life=5):
        """Products close to a history given oldest first; recent items weigh more.

        Content similarity is fused with co-visitation when user events were provided.
        """
        if not liked:
            raise ValueError("give at least one product id")
        rows = self.rows(liked)
        w = 0.5 ** (np.arange(len(rows))[::-1] / half_life)
        allowed = self.mask(filters)
        allowed = np.ones(len(self.items), dtype=bool) if allowed is None else allowed
        allowed[rows] = False
        taste = normalize((w[:, None] * self.vectors.vectors(rows)).sum(0)[None])[0]
        content, _ = self.vectors.search(taste, max(4 * k, 100), self.plan.rerank_factor, allowed)
        together = {}
        for r, x in zip(rows, w):
            for other, count in self.covisit.get(self.ids[r], {}).items():
                j = self.row.get(other)
                if j is not None and allowed[j]:
                    together[j] = together.get(j, 0) + x * count
        order, ranks = fuse([("content", 1.0, content),
                             ("bought_together", 1.0, sorted(together, key=together.get, reverse=True)[:200])])
        return [self.result(i, ranks=ranks[i]) for i in order[:k]]

    def learn_events(self, events, max_history=50, keep=50):
        """events: rows of user_id, product_id, optional timestamp. Stores normalized co-visitation."""
        e = pd.DataFrame(events)
        e = e.sort_values("timestamp") if "timestamp" in e else e
        e["product_id"] = e["product_id"].map(str)
        e = e[e["product_id"].isin(self.row)].drop_duplicates(["user_id", "product_id"], keep="last")
        count, pair = e["product_id"].value_counts().to_dict(), {}
        for _, h in e.groupby("user_id")["product_id"]:
            h = h.tolist()[-max_history:]
            for a in h:
                for b in h:
                    if a != b:
                        pair.setdefault(a, {})
                        pair[a][b] = pair[a].get(b, 0) + 1 / np.log2(1 + len(h))
        self.covisit = {a: dict(sorted(((b, round(c / (count[a] * count[b]) ** 0.5, 5)) for b, c in d.items()),
                                       key=lambda x: -x[1])[:keep]) for a, d in pair.items()}
        return len(self.covisit)


def plain(v):
    """JSON-safe scalar."""
    if isinstance(v, np.generic):
        v = v.item()
    if v is None or (isinstance(v, float) and v != v) or v is pd.NaT:
        return None
    return v if isinstance(v, (str, int, float, bool)) else to_text(pd.Series([v]))[0]


def fuse(lists, c=60):
    """Weighted reciprocal rank fusion. `lists` holds (name, weight, ranked rows)."""
    score, ranks = {}, {}
    for name, w, rows in lists:
        for r, i in enumerate(rows):
            i = int(i)
            score[i] = score.get(i, 0) + w / (c + r)
            ranks.setdefault(i, {})[name] = r + 1
    return sorted(score, key=score.get, reverse=True), ranks
