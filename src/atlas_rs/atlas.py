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
from .finetune import learn, recall
from .metrics import bootstrap_ci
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
        name = model if isinstance(model, str) or model is None else model.name
        if name and name != plan.model:  # same model as the plan: keep its tuned weight
            plan.model, plan.dense_weight = name, 0.25 if name == "atlas-local" else 1.0
        model = None if isinstance(model, str) else model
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
        """Products close to one id or to a history of ids, oldest first."""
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
        """Tune field weights, fine-tune the model, then rebalance BM25 and embeddings.

        `labels` holds query, product_id and an optional label from 0 to 1. A fifth of the queries is
        held out to decide what to keep. `model=False` tunes weights only. Other keywords go to the
        model's `fit`, for example `epochs`, `bs` and `lr`. `k` sets the recall@k to optimize. Returns a report.
        """
        return learn(self.engine, labels, model=model, **kw)

    def learn_events(self, events):
        """Use browsing or purchase histories in recommendations.

        `events` holds user_id, product_id and an optional timestamp. Replaces earlier events and
        returns how many products now have neighbors.
        """
        return self.engine.learn_events(events)

    def product(self, product_id):
        """One product as a dict."""
        return self.engine.result(self.engine.rows([product_id])[0])

    def export_browser(self, out, fields=None, max_mb=20, max_items=None):
        """Write a bundle that recommends in the browser. Everything in it becomes public."""
        from .browser import export
        return export(self.engine, out, fields, max_mb, max_items)

    def save(self, path):
        """Write the index to a folder, replacing an older one only once the new one is complete."""
        self.engine.save(path)

    @classmethod
    def load(cls, path):
        """Open a saved index."""
        return cls(Engine.load(path))

    def ui(self, **launch):
        """Open the search page (needs `pip install gradio`)."""
        from .ui import create_ui
        return create_ui(self).launch(**launch)
