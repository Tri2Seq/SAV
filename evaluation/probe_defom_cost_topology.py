"""Compare frozen DEFOM and SAV local matching topology on SCARED train."""

from __future__ import annotations

import argparse
import json
import re
import sys
from argparse import Namespace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from stereoanyvideo.datasets.endo_datasets import SCAREDDataset
from stereoanyvideo.models.core.stereoanyvideo import StereoAnyVideo
from stereoanyvideo.train_scared_adaptation import read_endodav_split


DEFAULT_DEFOM_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/DEFOM-Stereo"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sav_checkpoint", type=Path, required=True)
    parser.add_argument("--defom_root", type=Path, default=DEFAULT_DEFOM_ROOT)
    parser.add_argument("--defom_checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--split_file",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/EndoDAV/"
            "splits/scared_video/train_files.txt"
        ),
    )
    return parser.parse_args()


def defom_args() -> Namespace:
    return Namespace(
        dinov2_encoder="vitl",
        idepth_scale=0.5,
        hidden_dims=[128, 128, 128],
        corr_implementation="reg",
        shared_backbone=False,
        corr_levels=2,
        corr_radius=4,
        scale_list=[0.125, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
        scale_corr_radius=2,
        n_downsample=2,
        context_norm="batch",
        n_gru_layers=3,
        mixed_precision=False,
    )


def load_sav(path: Path) -> StereoAnyVideo:
    model = StereoAnyVideo()
    state = torch.load(path, map_location="cpu")
    if "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=True)
    return model.cuda().eval()


def load_defom(root: Path, checkpoint_path: Path):
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "core"))
    from core.defom_stereo import DEFOMStereo

    model = DEFOMStereo(defom_args())
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint.get("model", checkpoint), strict=True)
    return model.cuda().eval()


def resize_batch(
    batch: dict[str, torch.Tensor],
    height: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    images = batch["img"].cuda(non_blocking=True)
    disparity = batch["disp"][:, :, 0, 0].cuda(non_blocking=True)
    valid = batch["valid_disp"][:, :, 0].cuda(non_blocking=True)
    old_width = images.shape[-1]
    images = F.interpolate(
        images.flatten(0, 2),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    ).unflatten(0, images.shape[:3])
    disparity = F.interpolate(
        disparity.flatten(0, 1).unsqueeze(1),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )[:, 0].unflatten(0, disparity.shape[:2])
    disparity *= width / old_width
    valid = F.interpolate(
        valid.float().flatten(0, 1).unsqueeze(1),
        size=(height, width),
        mode="nearest",
    )[:, 0].unflatten(0, valid.shape[:2])
    return images, disparity, valid.bool()


def defom_evidence(
    model,
    image1: torch.Tensor,
    image2: torch.Tensor,
    disparity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    from core.corr import CorrBlock1D
    from core.utils.utils import get_danv2_io_size

    normalized1 = ((image1 - model.mean) / model.std).contiguous()
    normalized2 = ((image2 - model.mean) / model.std).contiguous()
    sizes = get_danv2_io_size(
        image1.shape[-2],
        image1.shape[-1],
        model.args.n_downsample,
    )
    _, dfeat1, dfeat2, _ = model.defomencoder(
        [normalized1, normalized2],
        sizes,
    )
    fmap1, fmap2 = model.fnet(
        [normalized1, normalized2],
        [dfeat1, dfeat2],
    )
    height, width = fmap1.shape[-2:]
    feature_disparity = F.interpolate(
        disparity.unsqueeze(1),
        size=(height, width),
        mode="bilinear",
        align_corners=True,
    )
    feature_disparity *= width / image1.shape[-1]
    x = torch.arange(width, device=image1.device).view(1, 1, 1, width)
    coords = x.expand(image1.shape[0], 1, height, width).float()
    correlation = CorrBlock1D(
        fmap1.float(),
        fmap2.float(),
        coords,
        radius=4,
        num_levels=2,
        scale_list=model.args.scale_list,
        scale_corr_radius=model.args.scale_corr_radius,
    )(feature_disparity, scaling=False)
    return correlation[:, :9], feature_disparity[:, 0]


def support_mask(
    disparity: torch.Tensor,
    valid: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    feature_disparity = F.interpolate(
        disparity.unsqueeze(1),
        size=(height, width),
        mode="bilinear",
        align_corners=True,
    )[:, 0]
    feature_disparity *= width / disparity.shape[-1]
    mask = F.interpolate(
        valid.float().unsqueeze(1),
        size=(height, width),
        mode="nearest",
    )[:, 0].bool()
    x = torch.arange(width, device=disparity.device).view(1, 1, width)
    for offset in range(-4, 5):
        candidate_x = x + offset - feature_disparity
        mask &= (candidate_x >= 0) & (candidate_x <= width - 1)
    return mask


def summarize_evidence(
    evidence: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float]:
    positive = evidence[:, 4]
    negatives = torch.cat([evidence[:, :4], evidence[:, 5:]], dim=1)
    prediction = evidence.argmax(dim=1)
    margin = positive - negatives.max(dim=1).values
    return {
        "pixels": int(mask.sum()),
        "misorder_count": int(((prediction != 4) & mask).sum()),
        "offset_error_sum": float(
            ((prediction - 4).abs().float() * mask).sum()
        ),
        "margin_sum": float((margin * mask).sum()),
    }


def main() -> None:
    args = parse_args()
    dataset = SCAREDDataset(
        aug_params=None,
        split="train",
        dataset_ids=list(range(1, 8)),
        sample_len=1,
        only_first_n_samples=1,
        sequence_keys=read_endodav_split(args.split_file),
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    sav = load_sav(args.sav_checkpoint)
    defom = load_defom(args.defom_root, args.defom_checkpoint)
    totals = {
        "sav": {
            "pixels": 0,
            "misorder_count": 0,
            "offset_error_sum": 0.0,
            "margin_sum": 0.0,
        },
        "defom": {
            "pixels": 0,
            "misorder_count": 0,
            "offset_error_sum": 0.0,
            "margin_sum": 0.0,
        },
    }
    clips = []
    for index, batch in enumerate(loader):
        if args.limit > 0 and index >= args.limit:
            break
        images, disparity, valid = resize_batch(
            batch,
            args.height,
            args.width,
        )
        with torch.inference_mode():
            sav_evidence, _ = sav.local_candidate_evidence(
                images[:, :, 0],
                images[:, :, 1],
                disparity,
                epsilon=0,
            )
            teacher_evidence, _ = defom_evidence(
                defom,
                images[:, 0, 0],
                images[:, 0, 1],
                disparity[:, 0],
            )
        sav_evidence = sav_evidence[:, 0]
        if teacher_evidence.shape[-2:] != sav_evidence.shape[-2:]:
            teacher_evidence = F.interpolate(
                teacher_evidence,
                size=sav_evidence.shape[-2:],
                mode="bilinear",
                align_corners=True,
            )
        mask = support_mask(
            disparity[:, 0],
            valid[:, 0],
            *sav_evidence.shape[-2:],
        )
        row = {
            "sav": summarize_evidence(sav_evidence, mask),
            "defom": summarize_evidence(teacher_evidence, mask),
        }
        name = batch["metadata"][0][0][0][0]
        match = re.search(r"dataset_(\d+)_keyframe_(\d+)", name)
        clips.append(
            {
                "name": (
                    f"d{match.group(1)}_k{match.group(2)}"
                    if match
                    else str(name)
                ),
                **row,
            }
        )
        for model_name in totals:
            for key, value in row[model_name].items():
                totals[model_name][key] += value
        print(f"processed {index + 1}/{len(loader)}", flush=True)

    aggregate = {}
    for name, values in totals.items():
        pixels = values["pixels"]
        aggregate[name] = {
            "pixels": pixels,
            "misorder_rate": values["misorder_count"] / pixels,
            "mean_candidate_offset_error": (
                values["offset_error_sum"] / pixels
            ),
            "mean_positive_margin": values["margin_sum"] / pixels,
        }
    output = {
        "config": vars(args),
        "aggregate": aggregate,
        "clips": clips,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, default=str) + "\n"
    )
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
