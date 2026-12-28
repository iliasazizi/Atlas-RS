"""LoRA post-training of Qwen3-Reranker with the losses in losses.py. Needs a GPU for real runs.

The relevance score is logit("yes") - logit("no") at the last position, as in the released model.
Stages chain through adapters:  pointwise -> {listwise, dpo, grpo}.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from atlas_rs.datasets.esci import WORK, group_ptr, load
from atlas_rs.metrics import bootstrap_ci, ndcg_per_query

from .losses import LOSSES

MODEL = "Qwen/Qwen3-Reranker-0.6B"
TASK = "Given a shopping query, judge whether the product satisfies every requirement of the query"
PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
          'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
          "<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def document(row):
    parts = [row.title, f"Brand: {row.brand}" if row.brand else "",
             f"Color: {row.color}" if row.color else "", row.bullet_point[:600]]
    return "\n".join(x for x in parts if x)


class Scorer(torch.nn.Module):
    def __init__(self, model, tok, maxlen=256):
        super().__init__()
        self.model, self.tok, self.maxlen = model, tok, maxlen
        self.yes, self.no = (tok.convert_tokens_to_ids(t) for t in ("yes", "no"))
        self.pre = tok.encode(PREFIX, add_special_tokens=False)
        self.suf = tok.encode(SUFFIX, add_special_tokens=False)

    def batch(self, queries, docs):
        body = [f"<Instruct>: {TASK}\n<Query>: {q}\n<Document>: {d}" for q, d in zip(queries, docs)]
        room = self.maxlen - len(self.pre) - len(self.suf)
        ids = self.tok(body, add_special_tokens=False, truncation=True, max_length=room)["input_ids"]
        ids = [self.pre + x + self.suf for x in ids]
        L, pad = max(map(len, ids)), self.tok.pad_token_id or 0
        x = torch.tensor([[pad] * (L - len(i)) + i for i in ids])
        m = torch.tensor([[0] * (L - len(i)) + [1] * len(i) for i in ids])
        dev = next(self.model.parameters()).device
        return x.to(dev), m.to(dev)

    def forward(self, queries, docs):
        x, m = self.batch(queries, docs)
        pos = (m.cumsum(1) - 1).clamp(min=0)
        out = self.model(input_ids=x, attention_mask=m, position_ids=pos, logits_to_keep=1).logits
        return (out[:, -1, self.yes] - out[:, -1, self.no]).float()


def lists(split, max_queries=None, seed=0):
    """[(query, documents, gains)] for one split."""
    j, p = load()
    j = j[j.split == split]
    ptr = group_ptr(j.query_id)
    rows = list(range(len(ptr) - 1))
    random.Random(seed).shuffle(rows)
    need = j.pidx.unique()
    docs = {i: document(r) for i, r in zip(need, p.iloc[need].itertuples())}
    q, d, g = j["query"].to_numpy(), j.pidx.to_numpy(), j.gain.to_numpy()
    return [(q[ptr[i]], [docs[k] for k in d[ptr[i]:ptr[i + 1]]], g[ptr[i]:ptr[i + 1]])
            for i in rows[:max_queries]]


def subsample(item, n, rng):
    """Cut a list to n products, always keeping one with the highest gain."""
    q, docs, g = item
    if len(docs) <= n:
        return item
    best = int(rng.choice(np.flatnonzero(g == g.max())))
    rest = rng.choice(np.setdiff1d(np.arange(len(docs)), [best]), n - 1, replace=False)
    keep = np.r_[best, rest]
    return q, [docs[i] for i in keep], g[keep]


@torch.no_grad()
def evaluate(scorer, data, bs=64):
    scorer.eval()
    S, G, ptr = [], [], [0]
    for q, docs, g in data:
        S += [scorer([q] * len(docs[i:i + bs]), docs[i:i + bs]).cpu().numpy()
              for i in range(0, len(docs), bs)]
        G.append(g)
        ptr.append(ptr[-1] + len(g))
    return ndcg_per_query(np.concatenate(S), np.concatenate(G), np.array(ptr))


def train(scorer, data, loss, steps, lr=5e-5, lists_per_step=4, list_size=12, seed=0, log=50):
    rng = np.random.default_rng(seed)
    params = [p for p in scorer.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    ref, history = {}, []
    if loss == "dpo":  # reference scores come from the starting weights, before any update
        batches = [[(i, subsample(data[i], list_size, rng))
                    for i in rng.integers(len(data), size=lists_per_step)] for _ in range(steps)]
        scorer.eval()
        with torch.no_grad():
            for s, b in enumerate(batches):
                ref[s] = [scorer([x[0]] * len(x[1]), x[1]) for _, x in b]
    for s in range(steps):
        scorer.train()
        b = batches[s] if ref else [(i, subsample(data[i], list_size, rng))
                                    for i in rng.integers(len(data), size=lists_per_step)]
        total = 0.0
        for n, (_, (q, docs, g)) in enumerate(b):  # one list at a time keeps memory flat
            if len(np.unique(g)) < 2 and loss != "pointwise":
                continue
            score = scorer([q] * len(docs), docs)[None]
            gains = torch.tensor(g, device=score.device)[None]
            value = LOSSES[loss](score, gains, torch.ones_like(gains, dtype=torch.bool),
                                 ref_scores=ref[s][n][None] if ref else None)
            (value / len(b)).backward()
            total += value.item() / len(b)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        history.append(total)
        if log and (s + 1) % log == 0:
            print(f"step {s + 1}/{steps} {loss} {np.mean(history[-log:]):.4f}", flush=True)
    return history


def add_lora(model, r=16):
    from peft import LoraConfig, get_peft_model
    return get_peft_model(model, LoraConfig(
        r=r, lora_alpha=2 * r, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))


def main():
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    a = argparse.ArgumentParser()
    a.add_argument("--model", default=MODEL)
    a.add_argument("--loss", choices=[*LOSSES, "none"], default="pointwise",
                   help="'none' only evaluates")
    a.add_argument("--init", help="adapter directory to start from")
    a.add_argument("--out", help="where to save the trained adapter")
    a.add_argument("--steps", type=int, default=3000)
    a.add_argument("--lr", type=float, default=5e-5)
    a.add_argument("--maxlen", type=int, default=256)
    a.add_argument("--list-size", type=int, default=12)
    a.add_argument("--eval-split", choices=["valid", "test"], default="valid")
    a.add_argument("--eval-queries", type=int, default=None)
    a.add_argument("--seed", type=int, default=0)
    a = a.parse_args()
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bf16 = dev == "cuda" and torch.cuda.is_bf16_supported()
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if bf16 else
                                                 torch.float32).to(dev)
    if a.init:
        model = PeftModel.from_pretrained(model, a.init, is_trainable=a.loss != "none")
    elif a.loss != "none":
        model = add_lora(model)
    scorer = Scorer(model, tok, a.maxlen)
    seconds = 0
    if a.loss != "none":
        t = time.time()
        train(scorer, lists("train"), a.loss, a.steps, a.lr, list_size=a.list_size, seed=a.seed)
        seconds = time.time() - t
        if a.out:
            model.save_pretrained(a.out)
    v = evaluate(scorer, lists(a.eval_split, a.eval_queries))
    row = dict(vars(a), ndcg=bootstrap_ci(v), train_seconds=round(seconds))
    print(json.dumps(row, indent=1))
    WORK.mkdir(parents=True, exist_ok=True)
    with Path("research/esci/results/llm_runs.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
