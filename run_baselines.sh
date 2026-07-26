#!/bin/bash
export PYTHONPATH=$(cd .. && pwd):$(pwd):$PYTHONPATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CK=./checkpoints/StereoAnyVideo_MIX.pth

# Full SCARED test set (datasets 8,9), half resolution -- headline baseline
CUDA_VISIBLE_DEVICES=0 python evaluation/evaluate_endo.py --dataset scared --split test \
  --sample_len 20 --resize 512 --ckpt $CK --gpu 0 \
  --out results/scared_test_zeroshot_512.json > logs/scared_test_512.log 2>&1 &

# SCARED train datasets (1-7), 3 clips per keyframe -- generalization gap + more diagnosis
CUDA_VISIBLE_DEVICES=1 python evaluation/evaluate_endo.py --dataset scared --split train \
  --sample_len 20 --only_first_n 3 --resize 512 --ckpt $CK --gpu 0 \
  --out results/scared_train_zeroshot_512.json > logs/scared_train_512.log 2>&1 &

# Private set, qualitative only, all 4 baselines
CUDA_VISIBLE_DEVICES=2 bash -c 'for b in 0.025 0.050 0.075 0.100; do
  python evaluation/evaluate_endo.py --dataset private --baseline $b --qualitative \
    --sample_len 20 --only_first_n 2 --resize 512 --gpu 0 \
    --viz_dir results/viz_private_$b \
    --out results/private_qual_$b.json; done' > logs/private_qual.log 2>&1 &

wait
