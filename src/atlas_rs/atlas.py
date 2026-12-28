"""The Python interface.

    from atlas_rs import Atlas

    shop = Atlas.build("products.csv", model="BAAI/bge-small-en-v1.5")
    shop.search("red running shoes", filters={"price": {"max": 80}})
    shop.recommend(["P123", "P456"])
    shop.evaluate(labels)      # recall of BM25, embeddings and both, with confidence intervals
    shop.learn(labels)         # tune and fine-tune, keeping only what helps
    shop.save("indexes/shop")
"""
import numpy as np
import pandas as pd

from . import sources
from .advisor import Constraints, advise, validate
from .engine import Engine, embed_all
from .esci.metrics import bootstrap_ci
from .finetune import learn, recall
from .models import HubModel, LocalModel
from .profile import profile


class Atlas:
    def __init__(self, engine):
        self.engine = engine

    @property
    def plan(self):
        return self.engine.plan

    def __len__(self):
        return len(self.engine.items)

    def __repr__(self):
        return f"Atlas({len(self):,} products, model={self.plan.model}, index={self.plan.index})"

    @staticmethod
    def advise(source, table=None, query=None, **constraints):
        """The plan for a catalogue. Keywords are Constraints fields: gpu, offline, currency..."""
        return advise(profile(sources.load(source, table, query)), Constraints(**constraints))

    @classmethod
    def build(cls, source, model=None, plan=None, table=None, query=None, **constraints):
        """`model` is a Hugging Face name, a local folder, "atlas-local", or a loaded model object."""
        df = sources.load(source, table, query)
        p = profile(df)
        plan = plan or advise(p, Constraints(**constraints))
        plan = plan.model_copy(deep=True)
        validate(plan, p)
        if isinstance(model, str):
            plan.model, model = model, None
        elif model is not None:
            plan.model = model.name
        if plan.model != "atlas-local":
            plan.dense_weight = 1.0
        return cls(Engine.build(df, plan, model))

    def with_model(self, model):
        """Same catalogue and text index with another embedding model. Only the vectors are recomputed."""
        from .engine import document
        from .vectors import RaBitQ
        if isinstance(model, str):
            model = HubModel(model)
        e = self.engine
        plan = e.plan.model_copy(deep=True)
        plan.model, plan.dense_weight = model.name, 0.25 if isinstance(model, LocalModel) else 1.0
        vectors = RaBitQ.build(embed_all(model, document(e.items, plan.embed)), plan.index)
        return Atlas(Engine(plan, e.items, e.bm25, vectors, model, e.covisit))

    @staticmethod
    def _table(rows):
        flat = [{"id": r["id"], "title": r["title"], **({"price": r["price"]} if "price" in r else {}),
                 **r["attributes"], **({"missing words": ", ".join(r["why"]["missing"])} if "why" in r else {})}
                for r in rows]
        return pd.DataFrame(flat)

    def search(self, query, k=10, filters=None, mode="hybrid", raw=False):
        """A DataFrame, or with `raw=True` the full results including why each product matched."""
        r = self.engine.search(query, k, filters, mode)
        return r if raw else self._table(r)

    def recommend(self, liked, k=10, filters=None, raw=False):
        r = self.engine.recommend([liked] if isinstance(liked, str) else list(liked), k, filters)
        return r if raw else self._table(r)

    def evaluate(self, labels, k=100, modes=("bm25", "dense", "hybrid"), good=0.5):
        """Recall@k per mode with a 95% interval, and the paired difference to BM25.

        `labels` holds query, product_id and an optional label. Use queries `learn` has not seen.
        """
        e = pd.DataFrame(labels)
        if "label" in e:
            e = e[e.label >= good]
        e = e.assign(row=e.product_id.map(str).map(self.engine.row)).dropna(subset=["row"])
        if e.empty:
            raise ValueError("none of the relevant products are in the catalogue")
        truth = e.astype({"row": int}).groupby("query").row.apply(set)
        found = {"bm25": lambda q: self.engine.lexical(q, k), "dense": lambda q: self.engine.semantic(q, k)[0],
                 "hybrid": lambda q: self.engine.rank(q, k)}
        r = {m: recall([found[m](q) for q in truth.index], truth, k) for m in modes}
        rows = []
        for m in modes:
            mean, lo, hi = bootstrap_ci(r[m])
            row = {"mode": m, "k": k, "queries": len(truth), "recall": mean, "low": lo, "high": hi}
            if "bm25" in r and m != "bm25":
                row["vs_bm25"], row["vs_low"], row["vs_high"] = bootstrap_ci(r[m] - r["bm25"])
            rows.append(row)
        return pd.DataFrame(rows).set_index("mode")

    def quantization(self, queries, k=100, rerank=(1, 2, 5, 10)):
        """Overlap of RaBitQ search with exact search, by number of candidates reranked."""
        v = self.engine.vectors
        q = self.engine.model.encode(list(queries), query=True)
        full = v.vectors(slice(None))
        exact = [set(np.argpartition(-(full @ x), k)[:k]) for x in q]
        return pd.Series({f * k: float(np.mean([len(set(v.search(x, k, f)[0]) & t) / k for x, t in zip(q, exact)]))
                          for f in rerank}, name="overlap with exact search")

    def learn(self, labels, model=True, **kw):
        return learn(self.engine, labels, model=model, **kw)

    def save(self, path):
        self.engine.save(path)

    @classmethod
    def load(cls, path):
        return cls(Engine.load(path))

    def ui(self, **launch):
        """Open the search page (needs `pip install gradio`)."""
        from .ui import create_ui
        return create_ui(self).launch(**launch)
