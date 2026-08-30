# S3L reproduction contract

This directory-level reproduction follows Wang et al., *Leveraging
Spatiotemporal Cues for Self-Supervised Stereo Depth Estimation in Endoscopic
Videos*, IEEE TMI 2026, DOI 10.1109/TMI.2026.3659145.

## What is reproduced

1. **DSCF** constructs groupwise stereo and normalized temporal cost volumes,
   aligns four feature groups with channel/spatial attention and deformable
   convolution, and performs stereo-residual progressive 3D coupling.
2. **MSSA** maintains recurrent state across frames and resolutions using small
   and large receptive-field ConvGRUs modulated by complementary spatial masks.
3. **Siamese probability-volume prediction** uses 49 geometrically spaced
   inverse-depth/disparity hypotheses spanning 2--164 and supports stereo and
   monocular outputs.
4. **Three-stage self-supervision** trains stereo reconstruction first, freezes
   the epoch-19 stereo teacher and encoder when temporal pose/reprojection is
   enabled at epoch 20, then freezes the epoch-29 temporal teacher. From epoch
   30 the student jointly distills both teacher probability volumes while the
   shared DSCF/MSSA decoder operates on the no-stereo monocular-video path.

The implementation lives in `models/s3l/`, the losses in
`losses/s3l_self_supervised.py`, and the training entry point in
`train_s3l_reproduction.py`. The configuration fixes the global training seed,
distributed sampler seed, and per-rank data-loader generator.

## Public-code boundary

The official S3L repository currently publishes the SCARED split and a partial
loader only. It does not publish the model, training loop, inference code, or
weights. The reproduction is therefore an independent implementation of the
paper specification. TiO-Depth's Apache-2.0 reference code is retained under
`third_party/TiO-Depth_official` to verify the inherited Siamese probability
volume and distillation semantics; no TiO source file is copied into the S3L
implementation.

The paper does not close every low-level choice. The following choices are
explicit and ablatable:

- a compact global/local encoder implements the stated FIT role;
- torchvision deformable convolution implements DSCF alignment;
- Monodepth2-style axis-angle/translation prediction implements the Motion
  Module;
- the current monocular probability head supplies target depth for backward
  feature warping;
- a gradient-derived half-object-edge mask implements the TiO/S3L hybrid
  teacher switch.

These are reproduction assumptions, not additional claimed contributions.

## SCARED protocol

- Train: D1 k1--k3; D2, D3, D6, D7 k1--k4. Total: 19 videos and 17,206
  frames.
- Test: D8 k0--k3 and D9 k0--k3. Total: 8 videos and 5,907 frames.
- Excluded: D4 and D5, at every API boundary, because their severe calibration
  inaccuracies and temporal misalignment invalidate the geometric losses.

The public S3L `group_5.txt` omits D9 k3 (309 frames), whereas the paper's
5,907-frame total includes it. `scripts/build_s3l_scared_manifest.py` follows
the paper-level total and fails if any expected sequence is incomplete.

## Commands

```bash
python scripts/build_s3l_scared_manifest.py \
  --root /home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed \
  --output splits/s3l_scared_local.json

torchrun --standalone --nproc_per_node=3 train_s3l_reproduction.py \
  --config configs/s3l_scared.yaml \
  --manifest splits/s3l_scared_local.json \
  --output checkpoints/s3l_reproduction

python evaluation/evaluate_s3l_reproduction.py \
  --checkpoint checkpoints/s3l_reproduction/epoch_29.pt \
  --output results/s3l_reproduction/scared_d8_d9_stereo_temporal.json

python evaluation/evaluate_s3l_reproduction.py \
  --checkpoint checkpoints/s3l_reproduction/epoch_50.pt \
  --output results/s3l_reproduction/scared_d8_d9_mono_temporal.json
```

Evaluation records equal-weight clip macro and valid-pixel pooled metrics in
separate fields. They must not be mixed in a single comparison.
