"""Small two-tower encoder trained from scratch: BPE tokens, learned pooling weights, projection.

Shared towers. InfoNCE with in-batch negatives, optional judged hard negatives, optional Matryoshka
prefixes and optional quantization-aware training (sign bits via a straight-through estimator).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers

from .data import WORK, load, norm_query, product_text

VARIANTS = {
    "base": dict(hard=False, mrl=False, qat=False),
    "hard": dict(hard=True, mrl=False, qat=False),
    "hard_mrl": dict(hard=True, mrl=True, qat=False),
    "hard_qat": dict(hard=True, mrl=False, qat=True),
}
DIM, MRL_DIMS, MAXLEN = 256, (64, 128, 256), 48


def tokenizer(work=WORK):
    path = Path(work) / "bpe.json"
    if path.exists():
        return Tokenizer.from_file(str(path))
    j, p = load(work)
    t = Tokenizer(models.BPE(unk_token="[UNK]"))
    t.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase()])
    t.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    queries = j[j.split == "train"]["query"].unique().tolist()
    texts = product_text(p).tolist() + queries * 3
    t.train_from_iterator(
        texts, trainers.BpeTrainer(vocab_size=40000, special_tokens=["[PAD]", "[UNK]"],
                                   continuing_subword_prefix="##", show_progress=False))
    t.save(str(path))
    return t


def encode_text(tok, texts, maxlen=MAXLEN):
    out = np.zeros((len(texts), maxlen), dtype=np.int32)
    for s in range(0, len(texts), 50000):
        for i, e in enumerate(tok.encode_batch(list(texts[s:s + 50000]))):
            ids = e.ids[:maxlen]
            out[s + i, :len(ids)] = ids
    return out


class Encoder(torch.nn.Module):
    def __init__(self, vocab, dim=DIM):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, dim, padding_idx=0)
        torch.nn.init.normal_(self.emb.weight, std=0.1)
        self.weight = torch.nn.Embedding(vocab, 1, padding_idx=0)
        torch.nn.init.zeros_(self.weight.weight)
        self.proj = torch.nn.Sequential(torch.nn.Linear(dim, 2 * dim), torch.nn.GELU(),
                                        torch.nn.Linear(2 * dim, dim))
        self.log_t = torch.nn.Parameter(torch.tensor(np.log(20.0), dtype=torch.float32))

    def forward(self, ids):
        w = self.weight(ids).squeeze(-1).masked_fill(ids == 0, -1e4).softmax(1)
        x = (self.emb(ids) * w[..., None]).sum(1)
        return x + self.proj(x)


def sign_ste(x):
    x = F.normalize(x, dim=1)
    s = torch.sign(x) / x.shape[1] ** 0.5
    return x + (s - x).detach()


def similarity(model, q, d, qat, mrl):
    """One logit matrix per training view of the vectors."""
    t = model.log_t.exp().clamp(max=100)
    views = [(F.normalize(q[:, :k], dim=1), F.normalize(d[:, :k], dim=1))
             for k in (MRL_DIMS if mrl else (DIM,))]
    if qat:  # full-precision query against 1-bit product codes
        views.append((F.normalize(q, dim=1), sign_ste(d)))
    return [t * a @ b.T for a, b in views]


@torch.no_grad()
def embed(model, ids, bs=8192):
    model.eval()
    return torch.cat([F.normalize(model(torch.from_numpy(ids[i:i + bs]).long()), dim=1)
                      for i in range(0, len(ids), bs)]).numpy()


def train(variant, queries_mask, judgments, prod_ids, query_ids, vocab, epochs=4, bs=1024, seed=0):
    """`queries_mask` selects the judgment rows whose queries may be trained on."""
    cfg = VARIANTS[variant]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    j = judgments[queries_mask]
    pos = j[j.esci_label == "E"]
    pq, pp = pos.qrow.to_numpy(), pos.pidx.to_numpy()
    neg = j[j.esci_label != "E"].groupby("qrow").pidx.apply(np.array).to_dict()
    positives = pos.groupby("qrow").pidx.apply(set).to_dict()
    model = Encoder(vocab)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    steps = epochs * (len(pq) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
    for _ in range(epochs):
        order = rng.permutation(len(pq))
        for b in range(0, len(order) - bs + 1, bs):
            i = order[b:b + bs]
            qs, ps = pq[i], pp[i]
            docs = ps
            if cfg["hard"]:
                docs = np.r_[ps, [rng.choice(neg[q]) if q in neg else rng.integers(len(prod_ids))
                                  for q in qs]]
            # Known positives of the same query must not be used as negatives.
            false_neg = np.zeros((len(qs), len(docs)), dtype=bool)
            uniq, inv = np.unique(qs, return_inverse=True)
            for u, q in enumerate(uniq):
                false_neg[inv == u] = np.isin(docs, list(positives[q]))
            false_neg[np.arange(len(qs)), np.arange(len(qs))] = False
            q = model(torch.from_numpy(query_ids[qs]).long())
            d = model(torch.from_numpy(prod_ids[docs]).long())
            fn = torch.from_numpy(false_neg)
            loss = sum(F.cross_entropy(s.masked_fill(fn, -1e4), torch.arange(len(qs)))
                       for s in similarity(model, q, d, cfg["qat"], cfg["mrl"]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    return model


def query_table(j):
    """Unique queries in a fixed order; adds `qrow`, the row of each judgment's query."""
    q = j.drop_duplicates("query_id")[["query_id", "query", "split"]].reset_index(drop=True)
    j = j.assign(qrow=j.query_id.map(dict(zip(q.query_id, q.index))))
    return j, q


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--variants", nargs="+", default=list(VARIANTS))
    a.add_argument("--epochs", type=int, default=4)
    a.add_argument("--folds", type=int, default=5)
    a = a.parse_args()
    j, p = load()
    j, q = query_table(j)
    tok = tokenizer()
    prod_ids = encode_text(tok, product_text(p).tolist())
    query_ids = encode_text(tok, q["query"].map(norm_query).tolist(), 24)
    vocab = tok.get_vocab_size()
    is_train = (j.split == "train").to_numpy()
    log = {}
    for v in a.variants:
        t = time.time()
        m = train(v, is_train, j, prod_ids, query_ids, vocab, a.epochs)
        np.save(WORK / f"prod_{v}.npy", embed(m, prod_ids))
        np.save(WORK / f"query_{v}.npy", embed(m, query_ids))
        torch.save(m.state_dict(), WORK / f"enc_{v}.pt")
        log[v] = round(time.time() - t)
        print(v, log[v], "s", flush=True)
    # Out-of-fold similarities for the reranker: a training query is never scored by an encoder
    # that saw its labels, otherwise the feature looks far better in training than at test time.
    if a.folds:
        e = np.load(WORK / "query_hard.npy"), np.load(WORK / "prod_hard.npy")
        sim = np.einsum("ij,ij->i", e[0][j.qrow], e[1][j.pidx])
        fold = (j.qrow % a.folds).to_numpy()
        for f in range(a.folds):
            m = train("hard", is_train & (fold != f), j, prod_ids, query_ids, vocab, a.epochs)
            r = is_train & (fold == f)
            up, inv = np.unique(j.pidx[r], return_inverse=True)
            sim[r] = np.einsum("ij,ij->i", embed(m, query_ids)[j.qrow[r]], embed(m, prod_ids[up])[inv])
            print("fold", f, flush=True)
        np.save(WORK / "dense_oof.npy", sim.astype("float32"))
    (WORK / "encoder_seconds.json").write_text(json.dumps(log))


if __name__ == "__main__":
    main()
