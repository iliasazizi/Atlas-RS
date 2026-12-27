#!/usr/bin/env bash
# Post-train Qwen3-Reranker-0.6B on one GPU: pointwise SFT, then three second stages from it.
# Learning rates should be tuned on the validation split before the test split is used.
set -euo pipefail
STEPS=${STEPS:-3000}
N=${N:-500}   # validation queries per evaluation
run() { python -m atlas_rs.esci.llm --eval-queries "$N" "$@"; }
run --loss none
run --loss pointwise --steps "$STEPS" --out work/llm_pointwise
for loss in pointwise listwise dpo grpo; do
  run --loss $loss --init work/llm_pointwise --steps "$STEPS" --lr 2e-5 --out "work/llm_2nd_$loss"
done
