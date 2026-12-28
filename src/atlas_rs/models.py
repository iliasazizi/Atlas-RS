"""Embedding models behind one interface: a local one trained on the catalogue, or any
sentence-transformers model."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ._extras import need
from .encoder import Encoder, encode_text
from .encoder import embed as run_encoder
from .vectors import normalize

PROMPTS = {  # (query prefix, product prefix) published with each model family
    "e5": ("query: ", "passage: "),
    "bge-small-en": ("Represent this sentence for searching relevant passages: ", ""),
    "Qwen3-Embedding": ("Instruct: Given a shopping query, retrieve matching products\nQuery:", ""),
}


class LocalModel:
    """Small bag-of-subwords encoder. Needs no download and trains on CPU in minutes."""
    name = "atlas-local"

    def __init__(self, tokenizer, net):
        self.tok, self.net = tokenizer, net

    @classmethod
    def create(cls, texts, vocab=40000, seed=0):
        from tokenizers import Tokenizer, normalizers, pre_tokenizers, trainers
        from tokenizers import models as tk
        t = Tokenizer(tk.BPE(unk_token="[UNK]"))
        t.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase()])
        # Mark where words start rather than where they continue: with a continuation prefix the trainer
        # numbers its pieces in random order, and two builds of the same data would differ.
        t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.BertPreTokenizer(),
                                                   pre_tokenizers.Metaspace(prepend_scheme="always")])
        t.train_from_iterator(texts, trainers.BpeTrainer(
            vocab_size=vocab, special_tokens=["[PAD]", "[UNK]"], show_progress=False))
        torch.manual_seed(seed)
        return cls(t, Encoder(t.get_vocab_size()))

    def encode(self, texts, query=False):
        return run_encoder(self.net, encode_text(self.tok, [str(t).lower() for t in texts], 64))

    def fit(self, queries, docs, doc_of, negatives=None, epochs=4, bs=512, lr=2e-3, seed=0):
        """`queries[i]` matches `docs[doc_of[i]]`; `negatives[i]` optionally lists judged bad docs.

        Works on token ids drawn once, so texts are not kept in memory twice.
        """
        rng = np.random.default_rng(seed)
        Q = encode_text(self.tok, queries, 32)
        D = encode_text(self.tok, docs, 64)
        doc_of = np.asarray(doc_of)
        bs = min(bs, len(Q))
        text_id = {t: i for i, t in enumerate(dict.fromkeys(queries))}
        qid = np.array([text_id[t] for t in queries])
        known = {}
        for q, d in zip(qid, doc_of):
            known.setdefault(q, set()).add(d)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-2)
        steps = max(1, epochs * (len(Q) // bs))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
        self.net.train()
        for _ in range(epochs):
            order = rng.permutation(len(Q))
            for b in range(0, len(order) - bs + 1, bs):
                i = order[b:b + bs]
                d = doc_of[i]
                if negatives is not None:
                    d = np.r_[d, [rng.choice(negatives[k]) if len(negatives[k]) else rng.integers(len(D))
                                  for k in i]]
                same = np.array([[x in known[q] for x in d] for q in qid[i]])
                same[np.arange(len(i)), np.arange(len(i))] = False
                a = F.normalize(self.net(torch.from_numpy(Q[i]).long()), dim=1)
                p = F.normalize(self.net(torch.from_numpy(D[d]).long()), dim=1)
                s = self.net.log_t.exp().clamp(max=100) * a @ p.T
                loss = F.cross_entropy(s.masked_fill(torch.from_numpy(same), -1e4), torch.arange(len(i)))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                sched.step()
        self.net.eval()
        return self

    def clone(self):
        import copy
        return LocalModel(self.tok, copy.deepcopy(self.net))

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.tok.save(str(path / "tokenizer.json"))
        torch.save(self.net.state_dict(), path / "encoder.pt")
        (path / "model.json").write_text(json.dumps({"kind": "local"}))

    @classmethod
    def load(cls, path):
        from tokenizers import Tokenizer
        t = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
        net = Encoder(t.get_vocab_size())
        net.load_state_dict(torch.load(Path(path) / "encoder.pt", weights_only=True))
        net.eval()
        return cls(t, net)


class HubModel:
    """Any sentence-transformers model, by Hugging Face name or local folder."""

    def __init__(self, name, st=None):
        if st is None:
            st = need("sentence_transformers", "hub").SentenceTransformer(name)
            # Product texts are short; long limits only cost memory and time.
            st.max_seq_length = min(st.max_seq_length or 256, 256)
        self.name, self.st = name, st
        self.prompts = next((v for k, v in PROMPTS.items() if k in name), ("", ""))

    def encode(self, texts, query=False):
        prefix = self.prompts[0 if query else 1]
        cuda = self.st.device.type == "cuda"
        texts = [prefix + t for t in texts]

        def run(half):
            with torch.autocast("cuda", torch.float16, enabled=half):
                return self.st.encode(texts, batch_size=128 if cuda else 64, convert_to_numpy=True,
                                      show_progress_bar=False)
        x = run(cuda)
        if not np.isfinite(x).all():  # some models overflow in half precision
            x = run(False)
        return normalize(x)

    def fit(self, queries, docs, doc_of, negatives=None, epochs=1, bs=32, lr=2e-5, seed=0, out="work/st"):
        need("datasets", "hub")
        need("accelerate", "hub")
        from datasets import Dataset
        from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments
        from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
        rng = np.random.default_rng(seed)
        rows = {"anchor": [self.prompts[0] + q for q in queries],
                "positive": [self.prompts[1] + docs[d] for d in doc_of]}
        if negatives is not None:
            rows["negative"] = [self.prompts[1] + docs[rng.choice(n) if len(n) else rng.integers(len(docs))]
                                for n in negatives]
        cpu = not torch.cuda.is_available()
        args = SentenceTransformerTrainingArguments(
            output_dir=out, num_train_epochs=epochs, per_device_train_batch_size=bs, learning_rate=lr,
            warmup_steps=0.1, save_strategy="no", report_to=[], disable_tqdm=True, seed=seed, use_cpu=cpu,
            fp16=not cpu, logging_steps=100,
            # A query with several good products must not see one of them as another's negative.
            batch_sampler="no_duplicates")
        SentenceTransformerTrainer(self.st, args, train_dataset=Dataset.from_dict(rows),
                                   loss=MultipleNegativesRankingLoss(self.st)).train()
        return self

    def clone(self):
        import copy
        return HubModel(self.name, copy.deepcopy(self.st))

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.st.save(str(path / "st"))
        (path / "model.json").write_text(json.dumps({"kind": "hub", "name": self.name}))

    @classmethod
    def load(cls, path):
        meta = json.loads((Path(path) / "model.json").read_text())
        return cls(meta["name"], need("sentence_transformers", "hub").SentenceTransformer(str(Path(path) / "st")))


def load_model(path):
    kind = json.loads((Path(path) / "model.json").read_text())["kind"]
    return (LocalModel if kind == "local" else HubModel).load(path)


def pretrain_local(titles, docs, epochs=3, max_items=200_000, seed=0):
    """No labels needed: a few random title words act as the query for their own product."""
    rng = np.random.default_rng(seed)
    model = LocalModel.create(docs, seed=seed)
    pick = rng.permutation(len(docs))[:max_items]
    queries, target = [], []
    for i in pick:
        w = titles[i].split()
        if len(w) < 2:
            continue
        for _ in range(2):
            n = int(rng.integers(1, min(5, len(w)) + 1))
            queries.append(" ".join(w[j] for j in sorted(rng.choice(len(w), n, replace=False))))
            target.append(i)
    return model.fit(queries, docs, target, epochs=epochs, seed=seed) if len(queries) > 1 else model
