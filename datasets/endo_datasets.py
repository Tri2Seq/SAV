"""Endoscopy stereo video datasets: SCARED (quantitative) and the private
NeRF-rendered set (qualitative only -- its pseudo-GT disparity is not valid,
see docs/ENDO_DATA_NOTES.md).

Deliberately standalone: datasets/video_datasets.py imports
pytorch3d.renderer.cameras, whose compiled extension is ABI-incompatible with the
installed torch 2.4.0 in the `LAS` env. Nothing here needs pytorch3d.

Output format matches what StereoAnyVideo's evaluator consumes:
    img              (T, 2, 3, H, W) float, 0-255
    disp             (T, 1, 1, H, W) float, positive pixels
    valid_disp       (T, 1, H, W)    float
    depth2disp_scale [scalar]        fx * baseline
    metadata         [[name, (H, W), scale], ...] per frame per cam
"""

import os
import json
import logging
import os.path as osp
from glob import glob

import cv2
import numpy as np
import torch
import torch.utils.data as data

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

# SCARED ships disparity as uint16 PNG; the stored integer is disparity * 128.
# Verified empirically: warping right->left with raw/128 cuts photometric L1 from
# 28.4 to 6.3, while /64 and /256 give 28.9 and 21.7. Cross-checked against the
# depth maps, whose product with disparity is a tight constant (std/median 5e-5)
# equal to fx*baseline = 4288.6 = -P2[0,3] from stereo_calib.json.
SCARED_DISP_SCALE = 128.0

SCARED_TRAIN_IDS = [1, 2, 3, 4, 5, 6, 7]
SCARED_TEST_IDS = [8, 9]

SCARED_ROOT = "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed"
PRIVATE_ROOT = "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/data_240316_nerf_pGT"


def _read_rgb(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(f"Could not read image {path}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


class _EndoSequenceBase(data.Dataset):
    """Shared clip-list machinery. Subclasses fill self.samples."""

    def __init__(self, aug_params=None):
        self.samples = []
        self.augmentor = None
        if aug_params is not None and "crop_size" in aug_params:
            from stereoanyvideo.datasets.augmentor import (
                SequenceDispSparseFlowAugmentor,
            )
            self.augmentor = SequenceDispSparseFlowAugmentor(**aug_params)

    def __len__(self):
        return len(self.samples)

    # StereoAnyVideo's forward_batch_test slides a 20-frame kernel with stride 10
    # and drops stride//2 frames from each chunk edge, so very short clips come
    # back with fewer frames than they went in with (a 1-frame clip returns 0).
    MIN_CLIP_LEN = 12

    @classmethod
    def _clip_indices(
        cls,
        seq_len,
        sample_len,
        only_first_n,
        stride_clips=None,
        min_clip_len=None,
    ):
        step = sample_len if 0 < sample_len < seq_len else seq_len
        if min_clip_len is None:
            min_clip_len = cls.MIN_CLIP_LEN
        if step < min_clip_len:
            return []
        starts = []
        hop = stride_clips if stride_clips else step
        for s in range(0, seq_len - step + 1, hop):
            starts.append((s, step))
            if only_first_n > 0 and len(starts) >= only_first_n:
                break
        return starts


class SCAREDDataset(_EndoSequenceBase):
    """SCARED (MICCAI 2019) rectified stereo video with structured-light GT.

    Layout: <root>/dataset_<i>/keyframe_<j>/{data/{left_rectified,right_rectified,
    disparity}, stereo_calib.json}

    Split follows the challenge convention: datasets 1-7 train, 8-9 test.
    """

    def __init__(
        self,
        aug_params=None,
        root=SCARED_ROOT,
        split="test",
        dataset_ids=None,
        sample_len=20,
        only_first_n_samples=-1,
        stride=1,
        clip_hop=None,
        sequence_keys=None,
    ):
        super().__init__(aug_params)
        self.root = root
        self.split = split
        sequence_keys = set(sequence_keys) if sequence_keys is not None else None

        if dataset_ids is None:
            dataset_ids = SCARED_TRAIN_IDS if split == "train" else SCARED_TEST_IDS

        for ds_id in dataset_ids:
            for kf_dir in sorted(glob(osp.join(root, f"dataset_{ds_id}", "keyframe_*"))):
                seq_name = f"dataset_{ds_id}_{osp.basename(kf_dir)}"
                keyframe_id = int(osp.basename(kf_dir).split("_")[-1])
                if (
                    sequence_keys is not None
                    and (ds_id, keyframe_id) not in sequence_keys
                ):
                    continue
                try:
                    with open(osp.join(kf_dir, "stereo_calib.json")) as f:
                        calib = json.load(f)
                    # P2[0,3] = -fx * baseline
                    scale = -float(calib["P2"]["data"][3])

                    left = sorted(glob(osp.join(kf_dir, "data/left_rectified/*.png")))
                    right = sorted(glob(osp.join(kf_dir, "data/right_rectified/*.png")))
                    disp = sorted(glob(osp.join(kf_dir, "data/disparity/*.png")))
                    if not (len(left) == len(right) == len(disp)) or not left:
                        raise ValueError(
                            f"count mismatch L{len(left)} R{len(right)} D{len(disp)}"
                        )
                    left, right, disp = left[::stride], right[::stride], disp[::stride]
                    h, w = cv2.imread(left[0]).shape[:2]

                    for start, step in self._clip_indices(
                        len(left),
                        sample_len,
                        only_first_n_samples,
                        clip_hop,
                        min_clip_len=1 if split == "train" else self.MIN_CLIP_LEN,
                    ):
                        sl = slice(start, start + step)
                        self.samples.append({
                            "left": left[sl], "right": right[sl], "disp": disp[sl],
                            "name": seq_name, "scale": scale, "hw": (h, w),
                        })
                except Exception as e:
                    print(f"Skipping {seq_name}: {e}")
                    logging.warning(f"Skipping {seq_name}: {e}")

        assert self.samples, f"No SCARED samples found under {root}"
        print(f"Added {len(self.samples)} clips from SCARED {split} "
              f"(datasets {dataset_ids})")

    def __getitem__(self, index):
        s = self.samples[index]
        imgs, disps, valids = [], [], []
        for i in range(len(s["left"])):
            l = _read_rgb(s["left"][i])
            r = _read_rgb(s["right"][i])
            raw = cv2.imread(s["disp"][i], cv2.IMREAD_UNCHANGED)
            if raw is None:
                raise IOError(f"Could not read disparity {s['disp'][i]}")
            d = raw.astype(np.float32) / SCARED_DISP_SCALE
            v = d > 0
            imgs.append([l, r])
            disps.append([
                np.stack([d, np.zeros_like(d)], axis=-1),
                np.zeros((*d.shape, 2), dtype=np.float32),
            ])
            valids.append([v, np.zeros_like(v)])

        if self.augmentor is not None:
            imgs, disps, valids = self.augmentor(imgs, disps, valids)

        T = len(imgs)
        img_t = torch.stack([
            torch.stack([torch.from_numpy(np.ascontiguousarray(c)).permute(2, 0, 1).float()
                         for c in imgs[i]]) for i in range(T)
        ])
        disp_t = torch.stack([
            torch.from_numpy(np.ascontiguousarray(disps[i][0]))
            .permute(2, 0, 1)[:1]
            .float()[None]
            for i in range(T)
        ])
        valid_t = torch.stack([
            torch.from_numpy(np.ascontiguousarray(valids[i][0])).float()[None]
            for i in range(T)
        ])
        meta = [[[s["name"], s["hw"], s["scale"]] for _ in range(2)] for _ in range(T)]
        return {
            "img": img_t,
            "disp": disp_t,
            "valid_disp": valid_t,
            "depth2disp_scale": [s["scale"]],
            "metadata": meta,
        }


class PrivateNerfEndoDataset(_EndoSequenceBase):
    """Private NeRF-rendered endoscopic stereo (data_240316_nerf_pGT).

    Images only. The shipped disp/*.npy pseudo-GT is deliberately NOT loaded: it
    does not describe these image pairs (correlation 0.05 with measured disparity,
    versus 0.99 on SCARED), so it is unusable as an evaluation label. Use with
    --qualitative for label-free metrics.
    """

    def __init__(
        self,
        root=PRIVATE_ROOT,
        baseline="0.050",
        sequences=None,
        sample_len=20,
        only_first_n_samples=-1,
    ):
        super().__init__(None)
        self.root = root
        self.baseline = baseline
        self.split = "test"

        for seq_name in (sequences if sequences else sorted(os.listdir(root))):
            bdir = osp.join(root, seq_name, f"baseline_{baseline}")
            if not osp.isdir(bdir):
                continue
            try:
                left = sorted(glob(osp.join(bdir, "left/*.png")))
                right = sorted(glob(osp.join(bdir, "right/*.png")))
                if not left or len(left) != len(right):
                    raise ValueError(f"count mismatch L{len(left)} R{len(right)}")
                h, w = cv2.imread(left[0]).shape[:2]
                for start, step in self._clip_indices(
                    len(left), sample_len, only_first_n_samples
                ):
                    sl = slice(start, start + step)
                    self.samples.append({
                        "left": left[sl], "right": right[sl],
                        "name": f"{seq_name}_b{baseline}", "hw": (h, w),
                    })
            except Exception as e:
                print(f"Skipping {seq_name}: {e}")

        assert self.samples, f"No private samples found under {root}"
        print(f"Added {len(self.samples)} clips from private NeRF endo "
              f"(baseline {baseline})")

    def __getitem__(self, index):
        s = self.samples[index]
        img_t = torch.stack([
            torch.stack([
                torch.from_numpy(_read_rgb(p)).permute(2, 0, 1).float()
                for p in (s["left"][i], s["right"][i])
            ]) for i in range(len(s["left"]))
        ])
        meta = [[[s["name"], s["hw"]] for _ in range(2)] for _ in range(len(s["left"]))]
        return {"img": img_t, "metadata": meta}
