"""Use and compare Hugging Face models. Downloads about 130 MB for the default one.

Needs: pip install 'atlas-rs[hub]'
"""
import sys
from pathlib import Path

import pandas as pd

from atlas_rs import Atlas

DATA = Path(__file__).parent / "data"
name = sys.argv[1] if len(sys.argv) > 1 else "BAAI/bge-small-en-v1.5"
labels = pd.read_csv(DATA / "labels.csv")

local = Atlas.build(DATA / "products.csv", offline=True)
pretrained = local.with_model(name)  # reuses the text index, recomputes the vectors

for shop in (local, pretrained):
    print("\n", shop)
    print(shop.evaluate(labels, k=5)[["recall", "low", "high"]].round(3))
print("\nOverlap of 1-bit search with exact search, by candidates reranked")
print(pretrained.quantization(labels["query"][:100], k=10))
