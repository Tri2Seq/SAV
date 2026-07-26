#!/bin/bash
# Zero-shot baselines on SCARED + private set.
# Threads are capped: the box has 20 cores and several jobs share it.
export PYTHONPATH=$(cd .. && pwd):$(pwd):$PYTHONPATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=3
CK=./checkpoints/StereoAnyVideo_MIX.pth
E="python evaluation/evaluate_endo.py --threads 3 --gpu 0"

# Headline: full SCARED test set (datasets 8,9) at half resolution.
CUDA_VISIBLE_DEVICES=0 $E --dataset scared --split test \
  --sample_len 20 --resize 512 --ckpt $CK \
  --out results/scared_test_zeroshot_512.json > logs/scared_test_512.log 2>&1 &

# Train datasets (1-7): train/test gap plus extra diagnosis data.
CUDA_VISIBLE_DEVICES=1 $E --dataset scared --split train \
  --sample_len 20 --only_first_n 3 --resize 512 --ckpt $CK \
  --out results/scared_train_zeroshot_512.json > logs/scared_train_512.log 2>&1 &

# Private set, qualitative only, across all four rendered baselines.
CUDA_VISIBLE_DEVICES=2 bash -c "for b in 0.025 0.050 0.075 0.100; do
  $E --dataset private --baseline \$b --qualitative --sample_len 20 \
     --only_first_n 2 --resize 512 --viz_dir results/viz_private_\$b \
     --out results/private_qual_\$b.json; done" > logs/private_qual.log 2>&1 &

# Classical control on CPU, niced so it never starves the GPU jobs.
OMP_NUM_THREADS=4 nice -n 15 python evaluation/evaluate_sgbm.py --split test \
  --only_first_n 2 --resize 512 \
  --out results/scared_sgbm_512.json > logs/sgbm.log 2>&1 &

wait
echo "ALL DONE"
