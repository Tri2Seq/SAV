# CUT3R Backbone Pilot Manifest

Frozen before the four 200-step processes were launched on 2026-07-28.

## Source and Environment

- SAV base commit: `176f064d37fcacc1af348442328e8491b87f580e`
- CUT3R commit: `8bc15dc92a6d7fd92920b4ec81540d3dec7d3ecf`
- Python:
  `/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/envs/sav-cut3r/bin/python`
- PyTorch: `2.4.0+cu121`
- torchvision: `0.19.0+cu121`
- Transformers: `4.57.1`
- Pillow: `11.3.0`
- `pip freeze` SHA256:
  `a82b2cae6781b5cc3e4cc90dd4f857f20d07778544657240d151fa8a53a67336`
- CUT3R CUDA RoPE was compiled with `/usr/local/cuda` 12.2 against the
  PyTorch 2.4 environment.

## Artifact Hashes

- SAV checkpoint:
  `04a56e5ccc9694429ae1c5f26ff3e926c8e4fb475d06efeb36a10d651422da6a`
- CUT3R checkpoint:
  `45f7e98a0a64dbeb54901ae2b878cd8cd125f20a4497316483f0bd6f109f8103`
- Train split:
  `07eb13d9858ea372037ad60e139f8724fb13dbcc691a43c0f1ba6126d7f0d057`
- PyTorch 2.4 CUDA RoPE binary:
  `026d4c63260ad25d40c658c2da151da715d5f4b575d78f294f68c9c2ef952090`
- CUDA RoPE source:
  `0ae1a9517eba744fd619f98b3761766d384ab090d35df4314d8946db72c5ca51`
- Released-checkpoint widened attachment initialization:
  `da3c95c2a0872e1aa48a13eb7c06bb5b31cc5eaaeb98df9c1e264fc5f07b9b2a`

## Code Hashes

- `models/core/cut3r_features.py`:
  `62e5a271f69bdbe4f5561619719535b279485db19ac0675768dc5a416df912a6`
- `models/core/extractor.py`:
  `f21d1a9f24fcdc51e751c768e69dac2a88a4553ccd0f96381aa45fa0ef9ad895`
- `models/stereoanyvideo_model.py`:
  `71b8a81a1d147afbaeaf07c214ce7d4324a0ef181c9f0da65036065dda2ba176`
- `train_scared_adaptation.py`:
  `057d661b562c45fc783c37a934d0dc2e4a32ad3af9c7cb29e30df4771d96efbe`
- `evaluation/predict_sav_scared.py`:
  `4bd5b3fe9981162b0fefef999bc57130630c947b19285ee3a731f5f90e3ecc51`
- `evaluation/audit_cut3r_prelaunch.py`:
  `bb9c606febfaa5d0fc567b04b93a51adf6edec7f25d1595ebd9594116ea6cee2`
- `tests/test_cut3r_spatial_contract.py`:
  `7e2f4ce056a9e30efef68c7ca0bba78e0b4d1704625e1656489fd426b1e0ebf4`

## Common Arguments

```text
--checkpoint checkpoints/StereoAnyVideo_MIX.pth
--steps 200 --save_every 50
--lr 3e-5 --weight_decay 1e-5
--sample_len 5 --crop_size 192 320
--train_iters 6 --num_workers 2 --seed 0
--adaptation_mode full_core
--split_file splits/scared_video/backbone_pilot_train_d1_d5.txt
```

## GPU Branches

- GPU 0: `--depth_backbone vda`
  to `checkpoints/cut3r_backbone_pilot/vda`
- GPU 1: `--depth_backbone vda_wide`
  to `checkpoints/cut3r_backbone_pilot/vda_wide`
- GPU 2: `--depth_backbone cut3r --cut3r_state_mode stateful`
  to `checkpoints/cut3r_backbone_pilot/stateful`
- GPU 3: `--depth_backbone cut3r --cut3r_state_mode reset_history`
  to `checkpoints/cut3r_backbone_pilot/reset_history`

The three widened branches must write the same
`attachment_init_sha256.txt`. A mismatch invalidates all four branches.

## Passed Prelaunch Evidence

- `prelaunch-audit.json`: pass
- Official preprocessing max/mean absolute error: `0 / 0`
- Coordinate-ramp maximum error: `1.1368683772161603e-13`
- Hook output maximum difference: `0`
- Stateful/reset first frame: bit-identical
- Independent repeated calls and reverse call order: bit-identical
- External registered parameters and wrapper state keys: `0 / 0`
- End-to-end stateful and reset-history 1-step backward/save: pass
- End-to-end stateful checkpoint reload and five-frame prediction: pass
- Spatial/widened and existing unit tests: `23 passed`
