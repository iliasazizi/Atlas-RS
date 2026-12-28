"""Figures for the README, drawn from results/*.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25})
COLOR = {"base": "#8a8f98", "hard": "#2563a8", "hard_mrl": "#c2571a", "hard_qat": "#2c8a5b"}
LABEL = {"base": "in-batch negatives", "hard": "+ hard negatives", "hard_mrl": "+ hard, Matryoshka",
         "hard_qat": "+ hard, 1-bit aware"}
OUT = Path("research/esci/results")


def ranking():
    r = json.loads((OUT / "ranking.json").read_text())
    names = sorted((k for k in r["methods"] if k != "random"), key=lambda k: r["methods"][k][0])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, k in enumerate(names):
        m, lo, hi = r["methods"][k]
        c = "#c2571a" if "grpo" in k else "#2563a8" if "mlp" in k else "#8a8f98"
        ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=c, capsize=3)
        ax.text(hi + 0.0008, i, f"{m:.4f}", va="center", fontsize=9)
    ax.set_yticks(range(len(names)), [n.replace("mlp_pointwise+", "MLP, then ").replace(
        "mlp_pointwise", "MLP, pointwise only") for n in names])
    ax.set_xlabel("nDCG on judged lists, test queries (95% bootstrap interval)")
    fig.tight_layout()
    fig.savefig(OUT / "ranking.png", dpi=170)


def ann():
    rows = json.loads((OUT / "retrieval.json").read_text())["ann"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for v, c in COLOR.items():
        pts = [r for r in rows if r["variant"] == v and r["config"] == "float32"]
        axes[0].plot([r["ndis"] for r in pts], [r["overlap_exact"] for r in pts], "o-", color=c,
                     label=LABEL[v], ms=4)
        best = {}
        for r in rows:
            if r["variant"] == v and r["config"] not in ("binary_scan+rerank1000", "exact"):
                best[r["bytes"]] = max(best.get(r["bytes"], 0), r["product_recall"])
        xs = sorted(best)
        axes[1].plot(xs, [best[x] for x in xs], "o-", color=c, ms=4)
    axes[0].set(xlabel="distance computations per query (HNSW, float32)",
                ylabel="overlap@100 with exact search")
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].set(xscale="log", xlabel="bytes per product vector (graph excluded)",
                ylabel="recall@100 of Exact products")
    axes[1].set_xticks([32, 64, 128, 256, 1024], ["32", "64", "128", "256", "1024"])
    axes[1].minorticks_off()
    fig.tight_layout()
    fig.savefig(OUT / "ann.png", dpi=170)


if __name__ == "__main__":
    ranking()
    ann()
