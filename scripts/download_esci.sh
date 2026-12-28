#!/usr/bin/env bash
# Fetch the two ESCI parquet files (1.2 GB) and check them against the published checksums.
set -euo pipefail
base=https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset
mkdir -p raw
for f in examples products; do
  [ -s "raw/$f.parquet" ] || curl -fL "$base/shopping_queries_dataset_$f.parquet" -o "raw/$f.parquet"
done
sha256sum -c <<'SUMS'
4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a  raw/examples.parquet
25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265  raw/products.parquet
SUMS
