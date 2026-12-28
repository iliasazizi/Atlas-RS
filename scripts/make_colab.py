"""Write notebooks/atlas_pretrained_colab.ipynb with the package inside, so it needs no repository access."""
import base64
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def cell(kind, text, n):
    c = {"cell_type": kind, "id": f"c{n}", "metadata": {}, "source": text.strip("\n")}
    if kind == "code":
        c |= {"outputs": [], "execution_count": None}
    return c


with tempfile.TemporaryDirectory() as d:
    subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", d, "."], check=True)
    wheel = next(Path(d).glob("*.whl"))
    blob, name = base64.b64encode(wheel.read_bytes()).decode(), wheel.name

BASE = "https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset"
cells = [
    ("markdown", """
# Atlas RS with real pretrained models
Compares BM25, a small local model, `bge-small`, `multilingual-e5-small` and `Qwen3-Embedding-0.6B` on Amazon's ESCI
products, then fine-tunes `bge-small`.

**Before running:** Runtime > Change runtime type > T4 GPU. Then Runtime > Run all."""),
    ("code", f"""
# Atlas RS itself, packed in this cell
import base64, pathlib, subprocess, sys
pathlib.Path("{name}").write_bytes(base64.b64decode("{blob}"))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "{name}[hub,ui]"], check=True)
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none, this will be very slow")"""),
    ("code", f"""
# Amazon's ESCI data, 1.2 GB
import os
os.makedirs("raw", exist_ok=True)
for f in ("examples", "products"):
    if not os.path.exists(f"raw/{{f}}.parquet"):
        subprocess.run(["curl", "-fsSL", f"{BASE}/shopping_queries_dataset_{{f}}.parquet", "-o", f"raw/{{f}}.parquet"],
                       check=True)
subprocess.run([sys.executable, "-m", "atlas_rs.esci.data"], check=True)"""),
    ("code", """
# Settings. Lower PRODUCTS or remove Qwen for a faster run.
MODELS = ["BAAI/bge-small-en-v1.5", "intfloat/multilingual-e5-small", "Qwen/Qwen3-Embedding-0.6B"]
FINETUNE = "BAAI/bge-small-en-v1.5"
PRODUCTS, QUERIES, MAX_PAIRS = 100_000, 1000, 60_000"""),
    ("code", """
from atlas_rs.esci.pretrained import run, table
shop, results = run(MODELS, FINETUNE, PRODUCTS, QUERIES, MAX_PAIRS, bs=64)"""),
    ("code", """
print("RESULTS_JSON_START"); print(open("pretrained.json").read()); print("RESULTS_JSON_END")
table(results)"""),
    ("markdown", "## Try it from Python\n`shop` holds the fine-tuned model if fine-tuning helped."),
    ("code", """
shop.search("waterproof hiking boots for women", k=5)"""),
    ("code", """
first = shop.search("mechanical keyboard", k=1).id[0]
shop.recommend(first, k=5)"""),
    ("code", """
# Your own catalogue: a file, a DataFrame, or a database URL
import pandas as pd
from atlas_rs import Atlas
mine = pd.DataFrame({"id": ["a", "b", "c"], "title": ["Red trail shoes", "Blue rain jacket", "Steel water bottle"],
                     "brand": ["Acme", "Dune", "Acme"], "price": [79.0, 120.0, 19.5]})
Atlas.build(mine, model="BAAI/bge-small-en-v1.5").search("something to keep me dry", k=2)"""),
    ("markdown", "## Search page\nOn Colab, Gradio creates a temporary public link to these public ESCI products."),
    ("code", "shop.ui()"),
]
nb = {"cells": [cell(k, t, i) for i, (k, t) in enumerate(cells)], "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"}}}
out = Path("notebooks/atlas_pretrained_colab.ipynb")
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1))
print(out, round(out.stat().st_size / 1e3), "kB")
