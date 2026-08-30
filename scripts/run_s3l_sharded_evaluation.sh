#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 CHECKPOINT PREDICTION_DIR OUTPUT_JSON" >&2
  exit 2
fi

checkpoint=$1
prediction_dir=$2
output_json=$3
result_dir=$(dirname "$output_json")
stem=$(basename "$output_json" .json)
mkdir -p "$result_dir" "$prediction_dir"

PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python evaluation/evaluate_s3l_reproduction.py \
  --checkpoint "$checkpoint" --output "$result_dir/${stem}_shard0.json" \
  --prediction-dir "$prediction_dir" --workers 4 --clips d8k0 d9k0 &
pid0=$!
PYTHONPATH=. CUDA_VISIBLE_DEVICES=1 python evaluation/evaluate_s3l_reproduction.py \
  --checkpoint "$checkpoint" --output "$result_dir/${stem}_shard1.json" \
  --prediction-dir "$prediction_dir" --workers 4 --clips d8k2 d9k2 d9k3 &
pid1=$!
PYTHONPATH=. CUDA_VISIBLE_DEVICES=2 python evaluation/evaluate_s3l_reproduction.py \
  --checkpoint "$checkpoint" --output "$result_dir/${stem}_shard2.json" \
  --prediction-dir "$prediction_dir" --workers 4 --clips d8k1 d8k3 d9k1 &
pid2=$!

wait "$pid0" "$pid1" "$pid2"
PYTHONPATH=. python evaluation/merge_s3l_evaluations.py \
  "$result_dir/${stem}_shard0.json" \
  "$result_dir/${stem}_shard1.json" \
  "$result_dir/${stem}_shard2.json" \
  --output "$output_json"

