"""Run the released SLAM3R pipeline on one SCARED left-video clip."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--keyframe_dir", type=Path)
    source.add_argument("--keyframe_root", type=Path)
    parser.add_argument("--slam3r_root", type=Path, required=True)
    parser.add_argument("--i2p_model", type=Path, required=True)
    parser.add_argument("--l2w_model", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--keyframe_stride", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(0)
    sys.path.insert(0, str(args.slam3r_root))
    from slam3r.datasets.wild_seq import Seq_Data
    from slam3r.models import Image2PointsModel, Local2WorldModel
    from slam3r.pipeline.recon_offline_pipeline import (
        scene_recon_pipeline_offline,
    )

    i2p_model = Image2PointsModel.from_pretrained(
        str(args.i2p_model)
    ).to(args.device).eval()
    l2w_model = Local2WorldModel.from_pretrained(
        str(args.l2w_model)
    ).to(args.device).eval()
    keyframe_dirs = (
        [args.keyframe_dir]
        if args.keyframe_dir is not None
        else sorted(args.keyframe_root.glob("d*k*"))
    )
    for keyframe_dir in keyframe_dirs:
        dataset = Seq_Data(
            img_dir=str(keyframe_dir / "data/left_rectified"),
            img_size=224,
            num_views=args.max_frames,
            sample_freq=1,
            to_tensor=True,
            silent=True,
        )
        settings = SimpleNamespace(
            device=args.device,
            win_r=3,
            num_scene_frame=10,
            initial_winsize=5,
            conf_thres_l2w=12.0,
            conf_thres_i2p=1.5,
            num_points_save=10000,
            keyframe_stride=args.keyframe_stride,
            buffer_size=100,
            buffer_strategy="reservoir",
            max_num_register=10,
            norm_input=False,
            update_buffer_intv=1,
            test_name=keyframe_dir.name,
            save_all_views=False,
            save_preds=True,
            save_for_eval=False,
        )
        output_dir = (
            args.output_dir
            if args.keyframe_dir is not None
            else args.output_dir / keyframe_dir.name
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        scene_recon_pipeline_offline(
            i2p_model,
            l2w_model,
            dataset,
            settings,
            str(output_dir),
        )


if __name__ == "__main__":
    main()
