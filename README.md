<h1 align='center' style="text-align:center; font-weight:bold; font-size:2.0em;letter-spacing:2.0px;">
Stereo Any Video: <br> Temporally Consistent Stereo Matching<h1>      

<div align="center">
  <a href="https://arxiv.org/abs/2503.05549" target="_blank" rel="external nofollow noopener">
  <img src="https://img.shields.io/badge/Paper-arXiv-deepgreen" alt="Paper arXiv"></a>
  <a href="https://tomtomtommi.github.io/StereoAnyVideo/" target="_blank" rel="external nofollow noopener">
  <img src="https://img.shields.io/badge/Project-Page-9cf" alt="Project Page"></a>
</div>
</p>

![Demo](./assets/stereoanyvideo.gif)

## Research Fork: Read This First

> [!IMPORTANT]
> `main` is the stable Stereo Any Video (SAV) baseline and the navigation entry
> for this fork. The endoscopic research implementation is maintained on
> [`research/reversible-geometry-commitment-d1-7`](https://github.com/Tri2Seq/SAV/tree/research/reversible-geometry-commitment-d1-7),
> currently pinned at commit `36f615f`. Do not merge the research branches
> together: they are successive checkpoints on one development history, not
> independent feature branches.

This fork studies accurate stereo-video disparity for endoscopy under a strict
input contract: inference receives only a pre-rectified left/right RGB video.
Robot pose, recorded camera motion, depth, external optical flow, and physical
calibration are not model inputs. Benchmark calibration is used only by the
common evaluator to convert predicted pixel disparity to millimetres.

### Which branch should I use?

| Goal | Branch | Role |
|---|---|---|
| Reproduce the released SAV baseline | `main` | Upstream model, demo, training, and evaluation entry points. |
| Inspect the first SCARED integration | `endo-stereo` | Dataset validation and the initial endoscopic evaluation harness. |
| Inspect removal of recorded pose | `research/telemetry-free-kmm` | Classical RGB-derived pose and telemetry-free memory experiments. |
| Inspect the RGB-only video pilot | `research/video-only-stereo-transport` | RGB-derived transport and video fusion pilot. |
| Inspect the final pre-consolidation gate | `research/persistent-geometry-memory-d1-7` | Datasets1-7 development protocol and rejected RGC posterior pilot. |
| **Reproduce or extend the current work** | **`research/reversible-geometry-commitment-d1-7`** | **Canonical consolidated code, splits, tests, experiment records, and final result evidence.** |

All other `research/*` branches are archived hypothesis gates. Their commit
messages intentionally record both positive and negative decisions. They are
useful for tracing an ablation or a rejected direction, but they are not
alternative final implementations.

To see the complete ordered history:

```bash
git log --graph --oneline --decorate --all
```

### Canonical method and terminology

The primary accuracy system is a single ordered chain:

```text
pre-rectified stereo RGB
  -> frozen PromptStereo dense prior
  -> SIFT-based Canonical Geometric Memory (CGM)
  -> frozen BiDA8 video refinement
  -> Epipolar Scale Correction (ESC)
  -> dense pixel disparity
```

`Accuracy` in the experiment records refers to this chain. `Stream` is a
separate causal deployment study based on LAS2-L/S and KLT-CGM; it is not a
faster setting of the Accuracy model. Accuracy and Stream numbers must not be
combined in one ablation or treated as interchangeable checkpoints.

The current supported SCARED result covers datasets8-9, keyframes0-3: eight
20-frame clips and 160 frames. The complete Accuracy chain reaches 1.4857 px
EPE, 17.1957% Bad2, 1.3777 mm evaluator-converted depth MAE, and 0.7546 mm
DTCE. See
[`CLAIMS_FROM_RESULTS.md`](https://github.com/Tri2Seq/SAV/blob/research/reversible-geometry-commitment-d1-7/CLAIMS_FROM_RESULTS.md)
for the exact supported claim and its evidence boundary.

### Reproduction protocol

For a new, clean experiment, use the following split contract:

- train on SCARED datasets1-5;
- select architecture and hyperparameters on datasets6-7;
- evaluate datasets8-9 only after the method is frozen;
- use seed 0 for short pilots before any expanded run;
- report equal-weight clip averages and keep static keyframes4 out of video
  metrics.

Some archived logs predate this final protocol or explicitly document
diagnostic access to datasets8-9. Those records remain for provenance, but
their numbers are not interchangeable with the frozen final evaluation. Read
the protocol and split recorded beside each result before comparing it.

### Repository map on the canonical branch

| Path | What it contains |
|---|---|
| `models/core/` | SAV changes and experimental feature, correlation, LoRA, VDA, CUT3R, IGEV, and wavelet modules. |
| `evaluation/predict_*.py` | Adapters that cache predictions from SAV and external stereo baselines. |
| `evaluation/estimate_scared_metric_poses.py` | SIFT/KLT/LightGlue temporal matching and RGB-derived PnP. Use canonical intrinsics for the RGB-only protocol. |
| `evaluation/propagate_scared_kinematic_memory.py` | Fixed-anchor CGM transport. It supports both legacy calibrated and canonical-camera modes. |
| `evaluation/predict_bidastabilizer_cached.py` | Cached frozen BiDA8 refinement interface. |
| `evaluation/evaluate_lightglue_calibration.py` | GT-free left/right matching and robust ESC parameter estimation. |
| `evaluation/propagate_*.py` | Additional recorded-pose and RGB-derived geometric-memory variants. They are historical comparisons unless named above. |
| `evaluation/evaluate_*.py` | Common SCARED metric evaluation and controlled mechanism comparisons. |
| `evaluation/probe_*.py` | Small seed-0 gates; these are research probes, not final methods. |
| `train_*.py` and `evaluation/train_*.py` | Training and adaptation entry points for the explored backbones and refiners. |
| `splits/` | Versioned SCARED train/development/test manifests. |
| `tests/` | Protocol and tensor-contract checks for the added modules. |
| `CLAIMS_FROM_RESULTS.md` | Source of truth for claims supported by the final evidence. |
| `AUTO_REVIEW.md` and `REVIEW_STATE.json` | Adversarial review history and final review state. |
| `findings.md` | Chronological experiment notebook. |
| `refine-logs/` | Proposal, gate, ablation, and negative-result provenance. |

When files disagree, use this precedence order: executable code and `splits/`
at the pinned commit, then `CLAIMS_FROM_RESULTS.md`, then the dated experiment
record. `refine-logs/` and `findings.md` explain how a decision was reached;
they do not override the final protocol.

### Minimal checkout

```bash
git clone https://github.com/Tri2Seq/SAV.git
cd SAV
git checkout research/reversible-geometry-commitment-d1-7
git rev-parse --short HEAD  # expected: 36f615f

conda create -n sav python=3.10
conda activate sav
pip install -r requirements.txt
```

### Current reproduction level

This branch is a consolidated research snapshot, not a one-command packaged
release. It versions the model changes, adapters, split manifests, tests,
metric evaluator, and decision records. The final Accuracy result was assembled
from external PromptStereo and BiDA8 weights plus prediction caches stored
outside Git; there is currently no `run_macrostereo.py` that recreates the full
table from raw frames in one invocation.

Reproduce the system in stages: generate or obtain the dense-prior predictions,
estimate canonical-camera RGB motion, run CGM, apply the frozen BiDA8 stage,
estimate ESC from left/right matches, and evaluate the resulting disparities.
Start by checking the component interfaces rather than copying an absolute path
from an archived log:

```bash
python evaluation/predict_sav_scared.py --help
python evaluation/estimate_scared_metric_poses.py --help
python evaluation/propagate_scared_kinematic_memory.py --help
python evaluation/predict_bidastabilizer_cached.py --help
python evaluation/evaluate_lightglue_calibration.py --help
python evaluation/evaluate_scared_metric_stereo.py --help
```

Two geometry scripts retain `--intrinsics_mode calibrated` as a legacy default.
For the reported RGB-only protocol, pass `--intrinsics_mode canonical` to both
`estimate_scared_metric_poses.py` and
`propagate_scared_kinematic_memory.py`, with the same
`--canonical_focal_ratio`. Mixing calibrated and canonical modes changes the
input contract and invalidates a direct comparison.

Datasets, checkpoints, prediction caches, and experiment outputs are deliberately
not versioned. The canonical branch ignores `data/`, `checkpoints/`,
`predictions/`, `experiments/`, and `visualizations/`. Download the released SAV
weights below and obtain external-model weights from their respective upstream
projects. Store large artifacts outside the Git worktree and pass their roots to
the corresponding script.

## Original SAV Installation

Installation with cuda 12.2

<details>
  <summary>Setup the root for all source files</summary>
  <pre><code>
    git clone https://github.com/Tri2Seq/SAV.git
    cd SAV
    export PYTHONPATH=`(cd ../ && pwd)`:`pwd`:$PYTHONPATH
  </code></pre>
</details>

<details>
  <summary>Create a conda env</summary>
  <pre><code>
    conda create -n sav python=3.10
    conda activate sav
  </code></pre>
</details>

<details>
  <summary>Install requirements</summary>
  <pre><code>
    conda install pytorch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1 pytorch-cuda=12.1 -c pytorch -c nvidia
    pip install pip==24.0
    pip install pytorch_lightning==1.6.0
    pip install iopath
    conda install -c bottler nvidiacub
    pip install scikit-image matplotlib imageio plotly opencv-python
    conda install -c fvcore -c conda-forge fvcore
    pip install black usort flake8 flake8-bugbear flake8-comprehensions
    conda install pytorch3d -c pytorch3d
    pip install -r requirements.txt
    pip install timm
  </code></pre>
</details>

<details>
  <summary>Download VDA checkpoints</summary>
  <pre><code>
    cd models/Video-Depth-Anything
    sh get_weights.sh
  </code></pre>
</details>

## Inference a stereo video

```
sh demo.sh
```
Before running, download the checkpoints on [google drive](https://drive.google.com/drive/folders/1c7L065dcBWhCYYjWYo2edGOG605PnpXv?usp=sharing) . 
Copy the checkpoints to `./checkpoints/`

In default, left and right camera videos are supposed to be structured like this:
```none
./demo_video/
        ├── left
            ├── left000000.png
            ├── left000001.png
            ├── left000002.png
            ...
        ├── right
            ├── right000000.png
            ├── right000001.png
            ├── right000002.png
            ...
```

A simple way to run the demo is using SouthKensingtonSV.

To test on your own data, modify `--path ./demo_video/`. More arguments can be found and modified in ` demo.py`

## Dataset

Download the following datasets and put in `./data/datasets/`:
 - [SceneFlow](https://lmb.informatik.uni-freiburg.de/resources/datasets/SceneFlowDatasets.en.html)
 - [Sintel](http://sintel.is.tue.mpg.de/stereo)
 - [Dynamic_Replica](https://dynamic-stereo.github.io/)
 - [KITTI Depth](https://www.cvlibs.net/datasets/kitti/eval_depth_all.php)
 - [Infinigen SV](https://tomtomtommi.github.io/BiDAVideo/)
 - [Virtual KITTI2](https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/)
 - [SouthKensington SV](https://tomtomtommi.github.io/BiDAVideo/)


## Evaluation
```
sh evaluate_stereoanyvideo.sh
```

## Training
```
sh train_stereoanyvideo.sh
```

## Citation 
If you use our method in your research, please consider citing:
```
@inproceedings{jing2025stereo,
  title={Stereo any video: Temporally consistent stereo matching},
  author={Jing, Junpeng and Luo, Weixun and Mao, Ye and Mikolajczyk, Krystian},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages={20836--20846},
  year={2025}
}
```
