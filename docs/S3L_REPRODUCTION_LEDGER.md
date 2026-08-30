# S3L paper-to-code reproduction ledger

Reference: R. Wang et al., *Leveraging Spatiotemporal Cues for
Self-Supervised Stereo Depth Estimation in Endoscopic Videos*, IEEE TMI,
2026, DOI 10.1109/TMI.2026.3659145.

The official S3L repository publishes the split and a partial loader, but not
the model, trainer, inference program, weights, or low-level channel schedule.
This ledger maps every paper-level mechanism to the independent implementation
used by Chapter 4.

| Paper mechanism | Independent implementation | Executable check |
|---|---|---|
| FIT local/global multi-resolution encoder | `S3LEncoder`, `GlobalLocalBlock` | native 512x640 forward/backward tests |
| Four-way CA/SA/deformable alignment | `DSCF.channel_attention`, `spatial_attention`, `align` | DSCF shape and gradient tests |
| Groupwise stereo cost volume, Eq. (5) | `groupwise_correlation_volume` | vectorized-vs-reference correlation test |
| Normalized temporal cost volume, Eq. (6) | `normalized_temporal_volume` | vectorized-vs-reference correlation test |
| Stereo-residual progressive coupling, Eq. (7) | `CoupledCostFusion` | residual and dimension tests |
| Small/large ConvGRU with complementary masks | `MSSA`, `ConvGRUCell` | branch, attention, and recurrent-state tests |
| 49 geometric disparity hypotheses, 2--164 px | `DisparityDistribution` | endpoint, ratio, and expectation tests |
| Epoch 1--19 stereo supervision | `S3LSelfSupervisedLoss.stereo_stage` | stage-path and right-view-dependence tests |
| Frozen epoch-19 teacher at epoch 20 | trainer `stereo_teacher_model` | snapshot and no-gradient tests |
| Epoch 20--29 temporal reprojection/guidance | `temporal_stage`, `PoseNet`, geometry warps | stage-transition native-resolution smoke test |
| Frozen epoch-29 teacher at epoch 30 | trainer `temporal_teacher_model` | snapshot/resume and no-gradient tests |
| Half-object-edge dual-teacher distillation | `half_object_edge_mask`, `distillation_stage` | teacher-selection and stage-3 tests |
| Monocular-video final student | `stereo_enabled=False` in stage 3 | no-right-input invariance test |

## Frozen SCARED protocol

- Training: D1 k1--k3; D2, D3, D6, D7 k1--k4: 19 clips, 17,206 frames.
- Test: D8 and D9 k0--k3: 8 clips, 5,907 frames.
- D4 and D5 are rejected by manifest construction and dataset loading because
  their calibration and temporal alignment violate both stereo and temporal
  photometric supervision.
- Clip-equal macro and valid-pixel pooled metrics are emitted as separate JSON
  objects. They are never combined into one headline number.

## Paper-specified settings

- Input: 512x640; two consecutive frames per training sample.
- Optimizer: Adam, learning rate 1e-4, betas (0.5, 0.999).
- Learning-rate halving: epochs 20, 30, 40, and 45.
- Loss weights: 0.0008, 0.008, 0.01, 0.01, and 0.01.
- Total schedule: 50 epochs; global batch 12 on three GPUs.

## Explicit reconstruction choices

The paper does not specify every implementation detail. The local/global
encoder, deformable-convolution backend, pose-head parameterization, historical
feature warp depth, and half-object-edge construction are centralized in the
source and evaluated as reproduction choices. These choices can be replaced
without changing the split or the four paper-level mechanisms above.

## Mixed-precision geometry contract

The encoder, cost fusion, recurrent aggregation, and heads use mixed precision.
Camera inversion, backprojection, projection, and geometric resampling always
run in FP32. A native-resolution batch-four regression test enforces this
boundary. The contract was added after the first epoch-20 transition exposed
FP16 NaNs in batched geometric resampling; the epoch-19 checkpoint remained
finite, the invalid optimizer step was discarded, and training resumed from
that checkpoint. Replaying the exact first batch from all three distributed
ranks produces finite temporal reconstruction, consistency, guidance, and
total losses under the FP32 geometry contract.

## Reproduction commands

The locked three-GPU training command is recorded in the experiment metadata.
After epochs 19, 29, and 50 are available, the complete fixed evaluation is:

```bash
scripts/run_s3l_full_evaluation.sh \
  checkpoints/s3l_reproduction_locked_v2 \
  results/s3l_reproduction_locked_v2 \
  predictions/s3l_reproduction_locked_v2 \
  figures/s3l_reproduction_locked_v2
```

This command evaluates all 5,907 test frames at each stage, computes temporal
metrics separately, benchmarks the final student, and produces the stage table,
training curve, RGB/depth comparison grids, fixed-region crops, and matched-view
point-cloud figures. The evaluator maps epoch 19 to the stereo-only branch,
epoch 29 to the stereo-video branch, and epoch 50 to the distilled monocular-video
branch.
