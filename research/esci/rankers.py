"""Rerankers on interpretable features: LambdaMART, and an MLP trained with each loss in losses.py.

Question: starting from the same pointwise model and spending the same number of updates, does a
reinforcement objective (GRPO on nDCG) beat a listwise loss or DPO?
"""
import argparse
import copy
import json
import re
import time
from pathlib import Path

import bm25s
import lightgbm as lgb
import numpy as np
import torch

from atlas_rs.datasets.esci import WORK, group_ptr, load, norm_query, product_text
from atlas_rs.metrics import bootstrap_ci, ndcg_per_query

from .losses import LOSSES

WORD = re.compile(r"[a-z0-9]+")
NAMES = ["dense", "bm25_title", "bm25_full", "cover_title", "cover_full", "bigram_title",
         "num_match", "num_missing", "brand_in_query", "color_in_query", "jaccard", "q_len",
         "title_len", "has_bullets", "first_pos"]


def words(s):
    return WORD.findall(str(s).lower())


def bm25_pairs(texts, queries, qrow, pidx):
    ix = bm25s.BM25()
    ix.index(bm25s.tokenize(texts, stopwords="en", show_progress=False), show_progress=False)
    out = np.zeros(len(qrow), dtype="float32")
    ptr = group_ptr(qrow)
    vocab = ix.vocab_dict
    toks = bm25s.tokenize(queries, stopwords="en", show_progress=False, return_ids=False)
    for a, b in zip(ptr[:-1], ptr[1:]):
        ids = [vocab[t] for t in toks[qrow[a]] if t in vocab]
        if ids:
            out[a:b] = ix.get_scores_from_ids(ids)[pidx[a:b]]
    return out


def features(j, p, q):
    path = WORK / "features.npy"
    if path.exists():
        return np.load(path)
    qrow, pidx = j.qrow.to_numpy(), j.pidx.to_numpy()
    queries = q["query"].map(norm_query).tolist()
    X = np.zeros((len(j), len(NAMES)), dtype="float32")
    X[:, 0] = np.load(WORK / "dense_oof.npy")
    X[:, 1] = bm25_pairs(p.title.tolist(), queries, qrow, pidx)
    X[:, 2] = bm25_pairs(product_text(p, True).tolist(), queries, qrow, pidx)
    T = [words(t) for t in p.title]
    B = [set(words(b)) for b in p.bullet_point.str.slice(0, 600)]
    br, co = [words(t) for t in p.brand], [words(t) for t in p.color]
    Q = [words(t) for t in queries]
    for i, (a, d) in enumerate(zip(qrow, pidx)):
        qw, tw = Q[a], T[d]
        qs, ts = set(qw), set(tw)
        nq = max(len(qs), 1)
        nums = {w for w in qs if any(c.isdigit() for c in w)}
        full = ts | B[d] | set(br[d]) | set(co[d])
        qb = set(zip(qw, qw[1:]))
        hit = [tw.index(w) for w in qs & ts]
        X[i, 3:] = (len(qs & ts) / nq, len(qs & full) / nq,
                    len(qb & set(zip(tw, tw[1:]))) / max(len(qb), 1), len(nums & full),
                    len(nums - full), bool(br[d]) and set(br[d]) <= qs, bool(qs & set(co[d])),
                    len(qs & ts) / max(len(qs | ts), 1), len(qw), len(tw), bool(B[d]),
                    min(hit) if hit else 50)
    np.save(path, X)
    return X


def add_relative(X, ptr):
    """Append each feature's z-score inside its candidate list."""
    Z = np.zeros_like(X)
    for a, b in zip(ptr[:-1], ptr[1:]):
        Z[a:b] = (X[a:b] - X[a:b].mean(0)) / (X[a:b].std(0) + 1e-3)
    return np.hstack([X, Z])


def pad(X, g, ptr):
    n, L = len(ptr) - 1, int(np.diff(ptr).max())
    xs, gs = torch.zeros(n, L, X.shape[1]), torch.zeros(n, L)
    m = torch.zeros(n, L, dtype=torch.bool)
    for i, (a, b) in enumerate(zip(ptr[:-1], ptr[1:])):
        xs[i, :b - a], gs[i, :b - a], m[i, :b - a] = torch.from_numpy(X[a:b]), torch.from_numpy(g[a:b]), True
    return xs, gs, m


class MLP(torch.nn.Module):
    def __init__(self, d, h=128):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d, h), torch.nn.GELU(), torch.nn.Dropout(0.1),
            torch.nn.Linear(h, h), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def batches(m, gen, bs):
    """Random batches of similar-length lists, so little compute goes to padding."""
    n = m.sum(1)
    perm = torch.randperm(len(m), generator=gen)
    out = [b for chunk in perm.split(bs * 20) for b in chunk[n[chunk].argsort()].split(bs)]
    return [(out[k], int(n[out[k]].max())) for k in torch.randperm(len(out), generator=gen)]


def fit(model, loss, train, valid, epochs, lr, seed, bs=128, ref=None):
    """Train with one loss and keep the epoch with the best validation nDCG."""
    X, g, m = train
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    best, state, t = evaluate(model, valid), copy.deepcopy(model.state_dict()), time.time()
    for _ in range(epochs):
        model.train()
        for i, L in batches(m, gen, bs):
            x, gi, mi = X[i, :L], g[i, :L], m[i, :L]
            r = None
            if ref is not None:
                with torch.no_grad():
                    r = ref(x)
            value = LOSSES[loss](model(x), gi, mi, ref_scores=r, generator=gen)
            opt.zero_grad()
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        v = evaluate(model, valid)
        if v > best:
            best, state = v, copy.deepcopy(model.state_dict())
    seconds = time.time() - t
    model.load_state_dict(state)
    model.eval()
    return model, best, seconds


@torch.no_grad()
def predict(model, X):
    model.eval()
    return model(torch.from_numpy(X)).numpy()


def evaluate(model, valid):
    X, g, ptr = valid
    return float(np.nanmean(ndcg_per_query(predict(model, X), g, ptr)))


def lambdamart(D, seed):
    grade = {1.0: 3, 0.1: 2, 0.01: 1, 0.0: 0}
    lab = {s: np.array([grade[round(float(v), 2)] for v in D[s][1]]) for s in ("train", "valid")}
    sets = {s: lgb.Dataset(D[s][0], lab[s], group=np.diff(D[s][2])) for s in lab}
    params = dict(objective="lambdarank", metric="ndcg", eval_at=[50], label_gain=[0, 0.01, 0.1, 1],
                  lambdarank_truncation_level=50, learning_rate=0.05, num_leaves=31,
                  min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  verbose=-1, seed=seed)
    return lgb.train(params, sets["train"], 1000, valid_sets=[sets["valid"]],
                     callbacks=[lgb.early_stopping(50, verbose=False)])


def main():
    from .encoder import query_table
    a = argparse.ArgumentParser()
    a.add_argument("--seeds", type=int, default=5)
    a.add_argument("--epochs", type=int, default=10)
    a = a.parse_args()
    j, p = load()
    j, q = query_table(j)
    X = features(j, p, q)
    g = j.gain.to_numpy()
    D = {}
    for s in ("train", "valid", "test"):
        r = (j.split == s).to_numpy()
        ptr = group_ptr(j.query_id[r])
        D[s] = [add_relative(X[r], ptr), g[r], ptr]
    raw = X[(j.split == "test").to_numpy()]
    mu, sd = D["train"][0].mean(0), D["train"][0].std(0) + 1e-6
    for s in D:
        D[s][0] = ((D[s][0] - mu) / sd).clip(-8, 8).astype("float32")
    Xt, gt, pt = D["test"]
    per_query, res = {}, {"methods": {}, "seeds": {}, "paired_vs_listwise": {}, "lr": {}}

    rng = np.random.default_rng(0)
    per_query["random"] = np.mean([ndcg_per_query(rng.random(len(gt)), gt, pt) for _ in range(5)], 0)
    per_query["bm25"] = ndcg_per_query(raw[:, 1], gt, pt)
    per_query["dense"] = ndcg_per_query(raw[:, 0], gt, pt)

    def record(name, runs, seconds=None):
        per_query[name] = np.mean([ndcg_per_query(r, gt, pt) for r in runs], 0)
        res["seeds"][name] = [float(np.nanmean(ndcg_per_query(r, gt, pt))) for r in runs]
        if seconds:
            res.setdefault("train_seconds", {})[name] = float(np.mean(seconds))

    print("features ready", flush=True)
    models = [lambdamart(D, s) for s in range(a.seeds)]
    record("lambdamart", [m.predict(Xt) for m in models])
    gain = models[0].feature_importance("gain")
    names = NAMES + [n + "_z" for n in NAMES]
    res["importance"] = {names[i]: float(gain[i] / gain.sum()) for i in np.argsort(-gain)[:10]}

    print("lambdamart", res["seeds"]["lambdamart"], flush=True)
    train = pad(*D["train"])
    d = Xt.shape[1]
    warm = []
    for s in range(a.seeds):
        torch.manual_seed(s)
        warm.append(fit(MLP(d), "pointwise", train, D["valid"], a.epochs, 1e-3, s))
    record("mlp_pointwise", [predict(w[0], Xt) for w in warm], [w[2] for w in warm])
    # Second stage: same start, same number of updates, learning rate picked on validation (seed 0).
    for loss in ("pointwise", "listwise", "dpo", "grpo"):
        def second(s, lr):
            torch.manual_seed(100 + s)
            ref = warm[s][0] if loss == "dpo" else None
            return fit(copy.deepcopy(warm[s][0]), loss, train, D["valid"], a.epochs, lr, s, ref=ref)
        trial = {lr: second(0, lr) for lr in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)}
        lr = max(trial, key=lambda k: trial[k][1])
        res["lr"][loss] = {str(k): v[1] for k, v in trial.items()}
        runs = [trial[lr]] + [second(s, lr) for s in range(1, a.seeds)]
        record(f"mlp_pointwise+{loss}", [predict(r[0], Xt) for r in runs], [r[2] for r in runs])
        print(loss, lr, res["seeds"][f"mlp_pointwise+{loss}"], flush=True)

    for k, v in per_query.items():
        res["methods"][k] = bootstrap_ci(v)
        res["paired_vs_listwise"][k] = bootstrap_ci(v - per_query["mlp_pointwise+listwise"])
        print(f"{k:28s}", *(f"{x:.4f}" for x in res["methods"][k]), flush=True)
    res["undefined_queries"] = int(np.isnan(per_query["bm25"]).sum())
    Path("research/esci/results/ranking.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
