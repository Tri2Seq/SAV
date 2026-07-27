# Endoscopy data notes

Validation of the two datasets used for the endoscopic stereo work, and the env
constraints that shaped the eval code. All numbers here are reproducible with the
scripts named at the bottom.

## Summary

| Dataset | GT status | Role |
|---|---|---|
| SCARED (`scared_processed`) | **Validated, trustworthy** | Quantitative: EPE, bad-px, depth MAE |
| `data_240316_nerf_pGT` (private) | **Labels invalid** | Qualitative / label-free only |

## SCARED

Layout: `<root>/dataset_<1..9>/keyframe_<j>/{data/{left_rectified,right_rectified,
disparity,depthmap_rectified}, stereo_calib.json}`. 9 datasets x 5 keyframes,
~28k frames total, 1280x1024. Split follows the challenge convention: datasets
1-7 train, 8-9 test (5,909 test frames, matching the count used in published work).

### Disparity encoding: uint16 PNG, value = disparity x 128

This is not documented in the folder, so it was recovered two independent ways.

1. **Consistency with the depth maps.** For pixels valid in both, `disparity_raw *
   depth_raw` is near-constant: median 70,256,335 with std/median = 5e-5. Dividing
   by 128 x 128 gives 4288.1, which matches `-P2[0,3] = 4288.618` (= fx x baseline)
   from `stereo_calib.json` to 0.01%. So the two scale factors multiply to 128x128.
2. **Photometric warping** breaks the remaining ambiguity. Warping right->left with
   `raw/s` and measuring L1 against the left image:

   | s | max disp (px) | photo-L1 |
   |---|---|---|
   | 32 | 483.9 | 47.85 |
   | 64 | 242.0 | 28.93 |
   | **128** | **121.0** | **6.32** |
   | 256 | 60.5 | 21.74 |
   | 512 | 30.2 | 25.04 |

   No warp at all scores 28.39, so only `s = 128` explains the geometry.

Zero encodes "no ground truth" (~46% of pixels; the GT is structured-light data
warped by kinematics and does not cover newly revealed regions).

`depth2disp_scale = -P2[0,3]` is read per keyframe rather than hardcoded, since it
varies (4288.6 for dataset_1, 4452.4 for dataset_8).

### Independent quality check

OpenCV SGBM on `dataset_1/keyframe_1` frame 0 agrees with the GT at
**Pearson 0.9894 / Spearman 0.9882** (mean disparity 71.76 vs 70.91). The labels
describe the images.

### Keyframe 4 is intentionally static

`dataset_8/keyframe_4` and `dataset_9/keyframe_4` are the fifth keyframes
(zero-based numbering). Their raw directories contain one stereo pair, depth
TIFFs, calibration, and a point cloud, but no `rgb.mp4`,
`frame_data.tar.gz`, or `scene_points.tar.gz`. The matching
`test_dataset_8/9/keyframe_4` directories also contain only one stereo pair and
calibration.

This was audited with the dedicated `scared_toolkit` conda environment.
Running `scripts.extract_sequence_dataset` with disparity scale 128 reconstructs
exactly one frame for each keyframe. The regenerated left image, right image,
disparity PNG, and `stereo_calib.json` are byte-identical to
`scared_processed`. Therefore the processed data are not truncated and cannot
be repaired into videos. Keyframes 0--3 are the dataset 8/9 video protocol;
keyframe 4 may only be reported under a separate static-stereo protocol.

## Private set (`data_240316_nerf_pGT`) — labels are not usable

Layout: `<seq>/{center, baseline_{0.025,0.050,0.075,0.100}/{left,right,disp}}`,
47 sequences, ~246 frames each, 1222x577. The `disp/*.npy` maps are float32 and
dense. They look plausible, but they do not describe the images they ship with.

### Evidence

Warping right->left and measuring photometric L1 (lower is better):

| Data | no warp | warp w/ provided GT | warp w/ SGBM's own disparity |
|---|---|---|---|
| SCARED kf1 | 28.39 | **6.32 (+77.7%)** | 4.69 (+83.6%) |
| private b=0.100 | 11.32 | 11.29 (**+0.2%**) | 7.99 (+34.3%) |
| private b=0.025 | 8.52 | 7.64 (**+10.4%**) | 3.45 (+62.2%) |

The third column is the key control: **the renders are geometrically valid and
warpable** — an off-the-shelf classical matcher recovers real disparity from them.
It is specifically the shipped labels that fail. Structurally,
corr(SGBM, provided GT) = **0.05** on the private set versus **0.99** on SCARED.

### Recovery attempts, all rejected

Mean photometric L1 over 3 sequences x 2 frames at baseline 0.050:

| hypothesis | L1 |
|---|---|
| **no warp** | **14.362** (best) |
| GT flipud | 14.520 |
| GT x0.79 (resolution rescale) | 14.604 |
| GT x1 | 14.821 |
| GT fliplr | 15.095 |
| GT x1.58 | 15.677 |
| GT x2 | 16.212 |

Every transform is *worse than not warping at all*. Sign inversion and +/-2px
vertical shifts were also tested and rejected. The best-fit scale multiplier is
inconsistent frame to frame (0.0 / 0.75 / 2.0), so this is not one systematic
convention bug.

### Likely cause

Disparity means across the four baselines are *exactly* 1:2:3:4
(6.7497 / 13.4994 / 20.2492 / 26.9989), so they were computed analytically as
`f*B/Z` from a single depth map rather than measured. Meanwhile the measured
disparity between the renders is ~2.15x the claimed value and uncorrelated with it.
That points at the depth map or its scene scale, not the renderer. The NeRF
checkpoints are not in the data directory (only COLMAP sparse output under
`data_240316_nerf/*/sparse/0/`), so depth cannot be re-rendered locally.

### Consequence

`PrivateNerfEndoDataset` deliberately does not load `disp/*.npy`. The set is used
with `--qualitative` for label-free metrics only. Fixing the labels is future work.

## Environment constraints (`LAS` conda env, Python 3.12, torch 2.4.0+cu121)

Two breakages force the endoscopy eval path to be standalone:

- `hydra-core 1.1` raises `ValueError: mutable default ... override_dirname` on
  Python 3.12, so `evaluation/evaluate.py` cannot run. `evaluate_endo.py` takes
  argparse instead.
- `pytorch3d 0.7.7`'s compiled `_C` is ABI-incompatible with torch 2.4.0
  (`undefined symbol: _ZN3c107WarningC1E...`). `pytorch3d.renderer` and
  `pytorch3d.utils` fail to import, which rules out `datasets/video_datasets.py`
  and `evaluation/utils/eval_utils.py`. `pytorch3d.implicitron.tools.config` still
  works, so the model classes load fine. `datasets/endo_datasets.py` is therefore
  standalone, and the two metric functions are copied verbatim into
  `evaluate_endo.py` so numbers stay comparable.

Also missing: `third_party/RAFT/models/raft-things.pth`, so the RAFT-dependent
temporal metrics (TCM / OPW / RTC) are unavailable. EPE, bad-px, temporal EPE and
TCC do not need it.

Memory: the frozen Video-Depth-Anything DINOv2 branch OOMs on a 40GB A100 at
1280x1024 x 20 frames. Half resolution (640x512) is the default protocol; use
`--sample_len 12` for native-resolution runs.

## Reproducing

```bash
export PYTHONPATH=$(cd .. && pwd):$(pwd):$PYTHONPATH
python evaluation/evaluate_endo.py --dataset scared --split test --resize 512 \
    --out results/scared_test_zeroshot_512.json
python evaluation/evaluate_sgbm.py --split test --resize 512 \
    --out results/scared_sgbm_512.json     # classical control
python evaluation/evaluate_endo.py --dataset private --baseline 0.050 --qualitative \
    --out results/private_qual_0.050.json
```
