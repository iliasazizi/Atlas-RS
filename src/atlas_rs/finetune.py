"""Learn from labeled searches: tune field weights, fine-tune the model, and keep only what helps.

Labels are rows of query, product_id and an optional label in [0, 1] (default 1). Queries are split
by hash, so the gate below always scores queries that training never saw.
"""
import hashlib

import numpy as np
import pandas as pd

from .engine import Engine, document, embed_all, fuse
from .metrics import bootstrap_ci
from .vectors import RaBitQ


def prepare(engine: Engine, labels, good=0.5):
    e = pd.DataFrame(labels)
    if not {"query", "product_id"} <= set(e.columns):
        raise ValueError("labels need 'query' and 'product_id'")
    e["label"] = e["label"].astype(float) if "label" in e else 1.0
    e["query"] = e["query"].map(lambda q: " ".join(str(q).lower().split()))
    e["row"] = e["product_id"].map(str).map(engine.row)
    known = e[e.row.notna()].astype({"row": int})
    if known.empty:
        raise ValueError("none of the labeled products are in the catalogue")
    held = known["query"].map(lambda q: int(hashlib.md5(q.encode()).hexdigest(), 16) % 5 == 0)
    pos = known[known.label >= good]
    return {"train": known[~held], "held": known[held], "good": good, "unknown_products": len(e) - len(known),
            "truth": pos[held.loc[pos.index]].groupby("query").row.apply(set)}


def recall(found, truth, k):
    return np.array([len(set(map(int, f[:k])) & t) / min(k, len(t)) for f, t in zip(found, truth)])


def tune_fields(engine: Engine, data, k=100, max_queries=300, grid=(0, 0.25, 0.5, 1, 2, 4)):
    """Coordinate search over BM25 field weights, then over the weight of the dense list.

    Chooses on training queries and applies the result only if held-out recall does not drop.
    """
    train = data["train"][data["train"].label >= data["good"]].groupby("query").row.apply(set)
    train = train.sample(min(max_queries, len(train)), random_state=0)
    fields = list(engine.plan.bm25)
    pools = []
    for q in train.index:
        # Candidates that some weighting could plausibly bring into the top k.
        mixes = [engine.plan.bm25, {f: 1.0 for f in fields}, *({f: 1.0} for f in fields)]
        ids = np.unique(np.concatenate([np.argpartition(-x, min(1000, len(x) - 1))[:1000]
                                        for x in (engine.bm25.scores(q, m) for m in mixes)]))
        pools.append((ids, engine.bm25.parts(q, ids)))

    def score(w):
        r = []
        for (ids, parts), t in zip(pools, train):
            top = ids[np.argsort(-engine.bm25.combine(parts, w), kind="stable")[:k]]
            r.append(len(set(top.tolist()) & t) / min(k, len(t)))
        return float(np.mean(r))

    w = [engine.plan.bm25[f] for f in fields]
    best = score(w)
    for _ in range(2):
        for i in range(len(w)):
            for g in grid:
                trial = [*w[:i], g, *w[i + 1:]]
                if sum(trial) and (s := score(trial)) > best + 1e-6:
                    w, best = trial, s
    held = data["truth"].sample(min(1000, len(data["truth"])), random_state=0)
    old = engine.plan.bm25
    before = recall([engine.lexical(q, k) for q in held.index], held, k)
    engine.plan.bm25 = dict(zip(fields, map(float, w)))
    after = recall([engine.lexical(q, k) for q in held.index], held, k)
    diff = bootstrap_ci(after - before)
    applied = diff[0] >= 0
    if not applied:
        engine.plan.bm25 = old
    return {"applied": applied, "weights": engine.plan.bm25, "held_out_queries": len(held),
            "recall_before": float(before.mean()), "recall_after": float(after.mean()), "difference_ci": diff}


def tune_fusion(engine: Engine, data, k=100, max_queries=1000, grid=(0, 0.1, 0.25, 0.5, 1, 2, 4)):
    """Balance BM25 and embeddings on held-out queries: on its own training queries a fine-tuned
    model looks almost perfect and would take over the ranking."""
    train = data["truth"].sample(min(max_queries, len(data["truth"])), random_state=1)
    lex = [engine.lexical(q, 200) for q in train.index]
    den = [engine.semantic(q, 200)[0] for q in train.index]
    scores = {g: float(recall([fuse([("b", 1.0, a), ("d", g, b)])[0] for a, b in zip(lex, den)], train, k).mean())
              for g in grid}
    best, now = max(scores.values()), engine.plan.dense_weight
    # Ties say nothing, so they must not move the weight further than needed.
    tied = [g for g, s in scores.items() if s >= best - 1e-9]
    engine.plan.dense_weight = float(min(tied, key=lambda g: abs(g - now)))
    return {"dense_weight": engine.plan.dense_weight, "recall_by_weight": scores}


def finetune(engine: Engine, data, k=100, min_queries=50, max_pairs=None, **fit):
    """Fine-tune a copy of the model; swap it in only if held-out dense recall clearly improves."""
    train, truth = data["train"], data["truth"]
    n = train["query"].nunique()
    if n < min_queries or len(truth) < 10:
        return {"applied": False, "reason": f"{n} training and {len(truth)} held-out queries are too few"}
    truth = truth.sample(min(2000, len(truth)), random_state=0)
    pos = train[train.label >= data["good"]]
    if max_pairs and len(pos) > max_pairs:
        pos = pos.sample(max_pairs, random_state=0)
    bad = train[train.label < data["good"]].groupby("query").row.apply(np.array).to_dict()
    docs = document(engine.items, engine.plan.embed)
    negatives = [bad.get(q, np.zeros(0, int)) for q in pos["query"]] if bad else None
    before = recall([engine.semantic(q, k)[0] for q in truth.index], truth, k)
    model = engine.model.clone().fit(pos["query"].tolist(), docs, pos.row.tolist(), negatives, **fit)
    candidate = Engine(engine.plan, engine.items, engine.bm25, RaBitQ.build(embed_all(model, docs), engine.plan.index),
                       model, engine.covisit)
    after = recall([candidate.semantic(q, k)[0] for q in truth.index], truth, k)
    diff = bootstrap_ci(after - before)
    applied = diff[1] > 0
    if applied:
        engine.model, engine.vectors = candidate.model, candidate.vectors
    return {"applied": applied, "recall_before": float(before.mean()), "recall_after": float(after.mean()),
            "difference_ci": diff, "held_out_queries": len(truth), "training_queries": int(n),
            "reason": "held-out recall improved" if applied else "no clear held-out gain, so the old model stays"}


def learn(engine: Engine, labels, model=True, k=None, **kw):
    """Everything labels can teach, in order: field weights, model, then the fusion weight.

    Choices are judged by recall@k. By default k is 100, or less for a small catalogue, where
    recall@100 would be high whatever the settings and so could not tell them apart.
    """
    k = k or min(100, max(5, len(engine.items) // 50))
    data = prepare(engine, labels)
    if len(data["truth"]) == 0:
        raise ValueError("no held-out queries: provide more labeled queries")
    out = {"unknown_products": data["unknown_products"], "k": k, "fields": tune_fields(engine, data, k)}
    if model:
        out["model"] = finetune(engine, data, k, **kw)
    out["fusion"] = tune_fusion(engine, data, k)
    return out
