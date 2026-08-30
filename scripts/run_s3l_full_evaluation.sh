#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "usage: $0 CHECKPOINT_DIR RESULT_DIR PREDICTION_DIR FIGURE_DIR" >&2
  exit 2
fi

checkpoint_dir=$1
result_dir=$2
prediction_dir=$3
figure_dir=$4

mkdir -p "$result_dir" "$prediction_dir" "$figure_dir"

for stage in 1 2 3; do
  case "$stage" in
    1) epoch=19 ;;
    2) epoch=29 ;;
    3) epoch=50 ;;
  esac
  scripts/run_s3l_sharded_evaluation.sh \
    "$checkpoint_dir/epoch_${epoch}.pt" \
    "$prediction_dir/stage${stage}" \
    "$result_dir/d8d9_stage${stage}.json"
done

for stage in 1 2 3; do
  PYTHONPATH=. python evaluation/evaluate_s3l_temporal_metrics.py \
    --prediction-dir "$prediction_dir/stage${stage}" \
    --output "$result_dir/d8d9_stage${stage}_temporal.json" &
  temporal_pids[$stage]=$!
done
wait "${temporal_pids[1]}" "${temporal_pids[2]}" "${temporal_pids[3]}"

PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python evaluation/benchmark_s3l_runtime.py \
  --checkpoint "$checkpoint_dir/epoch_50.pt" \
  --output "$result_dir/runtime_stage3.json"

PYTHONPATH=. python evaluation/summarize_s3l_stages.py \
  --stage1 "$result_dir/d8d9_stage1.json" \
  --stage2 "$result_dir/d8d9_stage2.json" \
  --stage3 "$result_dir/d8d9_stage3.json" \
  --output "$result_dir/stage_summary.json" \
  --latex-output "$figure_dir/stage_table.tex"

PYTHONPATH=. python figures/plot_s3l_training.py \
  --log "$checkpoint_dir/training.jsonl" \
  --output "$figure_dir/training_curve.pdf"

PYTHONPATH=. python figures/plot_s3l_stage_results.py \
  --summary "$result_dir/stage_summary.json" \
  --temporal \
    "$result_dir/d8d9_stage1_temporal.json" \
    "$result_dir/d8d9_stage2_temporal.json" \
    "$result_dir/d8d9_stage3_temporal.json" \
  --output "$figure_dir/stage_results.pdf"

PYTHONPATH=. python figures/visualize_s3l_results.py \
  --prediction-dir "$prediction_dir/stage3" \
  --reference-prediction-dir "$prediction_dir/stage2" \
  --baseline-prediction-dir "$prediction_dir/stage1" \
  --output-dir "$figure_dir"
