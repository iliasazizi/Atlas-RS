# esci-ranker

Product search on Amazon's public [ESCI dataset](https://github.com/amazon-science/esci-data), from
retrieval to post-trained ranking. Two questions:

1. **Does a reinforcement objective (GRPO on nDCG) beat a well-tuned listwise loss for ranking?**
2. **How does the way an embedding model is trained change how well its vectors survive ANN search and
   compression?**

| Stage | Status |
|---|---|
| BM25, embedding models trained from scratch, HNSW with SQ, PQ and 1-bit codes | run, results below |
| LambdaMART and an MLP ranker trained with pointwise, listwise, DPO and GRPO losses | run, results below |
| The same losses on Qwen3-Reranker-0.6B with LoRA | code tested on a tiny random Qwen3; **no GPU results yet** |

Setup: US locale, reduced task-1 version. 482,105 products; 18,800 train, 2,088 validation and 8,956
test queries. Everything below ran on 2 CPU cores.

## 1. Ranking: GRPO did not beat listwise

Each second stage starts from the same pointwise model, gets the same number of epochs, and has its
learning rate picked on validation. Scores are means over 5 seeds.

| Ranker | Test nDCG | Difference to listwise (95% CI) |
|---|---|---|
| Random order | 0.7469 | |
| BM25 (title, brand, color, bullets) | 0.8177 | -0.0243 |
| Embedding similarity | 0.8232 | -0.0188 |
| LambdaMART | 0.8414 | -0.0006 [-0.0014, +0.0003] |
| MLP, pointwise | 0.8409 | -0.0011 [-0.0018, -0.0004] |
| pointwise, then GRPO | 0.8413 | -0.0007 [-0.0014, -0.0000] |
| pointwise, then DPO | 0.8417 | -0.0003 [-0.0011, +0.0005] |
| **pointwise, then listwise** | **0.8420** | |

![Ranking results](results/ranking.png)

All trained rankers sit within about 0.001 nDCG of each other. The objective barely matters here: these
15 features (30 with their per-list z-scores) look like the limit, not the loss. This says nothing yet
about an LLM ranker, which has far more capacity, and that is what the Qwen stage is for.

## 2. Embeddings and ANN search

Recall@100 of Exact products over the full catalogue, all test queries, exact search:

| Retriever | Recall@100 (95% CI) |
|---|---|
| BM25 | 0.528 [0.521, 0.536] |
| Dense, in-batch negatives | 0.473 [0.466, 0.480] |
| Dense, + hard negatives | 0.462 [0.455, 0.470] |
| Dense, + hard negatives, 1-bit aware | 0.463 [0.455, 0.471] |
| Dense, + hard negatives, Matryoshka | 0.446 [0.438, 0.453] |
| **BM25 + dense (RRF)** | **0.550 [0.543, 0.558]** |

These encoders are small bag-of-subword models with no pretraining, so losing to BM25 is expected.
Fusion still helps.

![ANN results](results/ann.png)

On the first 2,000 test queries:

- **Hard negatives make the vectors slightly harder to search.** At `efSearch=200`, HNSW needs 9% more
  distance computations (4,373 vs 4,027) for slightly lower overlap with exact search (0.949 vs 0.953).
- **8-bit codes are almost free**: 4x smaller, with recall within 0.001 of float32 at `efSearch=800`.
- **Matryoshka training pays off only if you truncate.** At 64 dimensions, recall is 0.384 against 0.305
  for the same model without it. At 256 dimensions it is 0.012 lower.
- **1-bit codes plus reranking** of 1,000 candidates with full vectors recover nearly all of exact search
  (0.450 vs 0.452) from a 32-byte scan. The full vectors must then be stored elsewhere.
- **1-bit aware training helps a little**: 0.415 vs 0.408 recall on 1-bit codes.

**A faiss pitfall found on the way.** `IndexHNSWPQ` with the inner-product metric built a badly connected
graph: overlap with exact search was 0.23, against 0.65 for an exhaustive scan of the same codes.
Switching to L2, which ranks unit vectors identically, gives 0.64. `tests/test_retrieval.py` guards it.

## 3. Qwen3-Reranker post-training

`llm.py` applies the same loss functions to `logit("yes") - logit("no")`:

```bash
pip install -e '.[llm]'
bash scripts/run_llm.sh     # baseline, pointwise SFT, then each second stage; needs a GPU
```

[`scripts/colab_llm.ipynb`](scripts/colab_llm.ipynb) runs a short version on Colab. "GRPO" here samples
rankings from a Plackett-Luce policy over the scores, takes one on-policy step per sample and has no KL
term, so it is a group-normalized policy gradient, not token-level RL.

## Reproduce

```bash
pip install -e '.[dev]'
make all      # downloads 1.2 GB; took a few hours on 2 cores
make test
```

## Method notes

- **Gains** are 1, 0.1, 0.01 and 0 for Exact, Substitute, Complement and Irrelevant, as in KDD Cup 2022.
- **Splits** are disjoint by normalized query text. 20% of test products also appear in training lists.
- **Out-of-fold feature.** Training queries get their embedding similarity from an encoder that never saw
  their labels. Otherwise the ranker would trust a feature that is much weaker at test time.
- **Intervals** resample queries. They do not cover training randomness, and they are not corrected for
  multiple comparisons. The GRPO interval only just excludes zero, so treat it as a tie in practice.

## Limitations

- Each encoder was trained with one seed, so small gaps between embedding variants are only indicative.
- Rerankers are scored on the judged lists, not end to end on retrieved candidates.
- Unjudged products count as misses in recall, which can penalize any retriever that finds new ones.
- A pretrained LLM may have seen ESCI, which is public. Check this before trusting its scores.

## Related

[Rerankers_bench](https://github.com/iliasazizi/Rerankers_bench), my earlier benchmark of rerankers.

Code is MIT licensed. ESCI is distributed by Amazon under Apache 2.0.
