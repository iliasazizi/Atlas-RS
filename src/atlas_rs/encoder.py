"""The small encoder behind `atlas-local`: subword embeddings, learned pooling weights, a projection."""
import numpy as np
import torch
import torch.nn.functional as F

DIM, MAXLEN = 256, 48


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


@torch.no_grad()
def embed(model, ids, bs=8192):
    model.eval()
    return torch.cat([F.normalize(model(torch.from_numpy(ids[i:i + bs]).long()), dim=1)
                      for i in range(0, len(ids), bs)]).numpy()
