# Benchmarks

Amazon's [ESCI](https://github.com/amazon-science/esci-data) dataset, US English: 482,105 products. Scores are recall@100 of
products labeled Exact, on 2,000 test queries used for nothing else. Everything ran offline on 2 CPU cores with the
`atlas-local` model. `learn` used the 20,888 other labeled queries.

## Search quality

| Setup | Recall@100 | Change (95% interval) |
|---|---|---|
| BM25, title only | 0.527 | |
| BM25, all text in one field | 0.558 | |
| **Advised fields (BM25F)** | **0.581** | +0.022 [+0.017, +0.028] over one field |
| Advised hybrid, no labels | 0.583 | +0.003 [-0.001, +0.006] over BM25F |
| **Hybrid after `learn`** | **0.599** | +0.016 [+0.009, +0.022] over hybrid without labels |

- **Choosing fields well** brought the largest gain, before training anything.
- **Fine-tuning** took the embeddings alone from 0.432 to 0.488. The model has no pretraining, so BM25 still beats it.

## What did not help

- **Tuning field weights**: -0.000 [-0.003, +0.002]. The default weights were already good here.
- **Hybrid without labels**: no clear gain with the local model. At equal weights it was worse than BM25 alone, which is why
  the local model starts with a weight of 0.25.
- **Summing one BM25 score per field**, as an early version did, was worse than a single field (0.531 against 0.552). That
  result on test queries prompted the switch to BM25F, which was then checked on validation queries.

## 1-bit search

256 dimensions, overlap of the top 100 with exact search:

| Candidates reranked | Overlap | Time per query |
|---|---|---|
| 100 | 0.618 | about 3 ms |
| 200 | 0.801 | about 3 ms |
| 500 | 0.930 | about 3 ms |
| 1,000 | 0.971 | about 4 ms |

Below one million products, 1-bit RaBitQ was no more accurate here than plain sign bits (0.630 against 0.631 without
reranking, on 500 queries). Its advantage appeared with clustered codes (0.695), which Atlas RS uses above one million.

## Size and time

| | |
|---|---|
| 1-bit codes | 40 bytes per product |
| Vectors for reranking, memory-mapped | 512 bytes per product |
| Text index | 564 bytes per product |
| Build | 11 minutes, 5.1 GB of memory at peak |
| `learn` | 8 minutes |
| Hybrid search, 100 results | about 35 ms |
| Browser bundle for 50,000 products | 7.3 MB |

## Reproduce

```bash
git clone https://github.com/iliasazizi/atlas-rs && cd atlas-rs
pip install -e '.[dev]'
make data benchmark       # downloads 1.2 GB
```

Raw numbers are in [`results/atlas.json`](https://github.com/iliasazizi/atlas-rs/blob/main/results/atlas.json).

## Pretrained models

Not measured yet. The
[Colab notebook](https://github.com/iliasazizi/atlas-rs/blob/main/notebooks/atlas_pretrained_colab.ipynb) compares three of
them on 100,000 products and fine-tunes one. Its scores cannot be compared with those above, because a smaller catalogue is
easier to search.

## Limits

Unlabeled products count as misses even when they are relevant. Intervals cover the choice of queries, not the randomness
of training. One dataset says little about other languages or kinds of shops.

An earlier study of ranking losses and embedding compression is in
[`research/esci`](https://github.com/iliasazizi/atlas-rs/tree/main/research/esci).
