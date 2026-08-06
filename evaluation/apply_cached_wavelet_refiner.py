"""Apply WTRefine to cached VDA features and disparity predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from stereoanyvideo.models.core.wavelet_refinement import WTRefine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = WTRefine().cuda().eval()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model", state))

    with torch.inference_mode():
        for clip_dir in sorted(args.cache_root.iterdir()):
            if not clip_dir.is_dir():
                continue
            output_dir = args.output_root / clip_dir.name.replace("_", "")
            output_dir.mkdir(parents=True, exist_ok=True)
            for feature_path in sorted(clip_dir.glob("vda_feature_*.npy")):
                index = feature_path.stem.rsplit("_", 1)[-1]
                feature = torch.from_numpy(
                    np.load(feature_path).astype(np.float32)
                )[None].cuda()
                prediction = torch.from_numpy(
                    np.load(
                        clip_dir / f"disparity_{index}.npy"
                    ).astype(np.float32)
                )[None, None].cuda()
                input_size = (feature.shape[-2] * 4, feature.shape[-1] * 4)
                scale = input_size[1] / prediction.shape[-1]
                prediction_input = F.interpolate(
                    prediction,
                    size=input_size,
                    mode="bilinear",
                    align_corners=False,
                )[:, 0] * scale
                refined = model(feature, prediction_input)[:, None]
                refined = F.interpolate(
                    refined,
                    size=prediction.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                ) / scale
                np.save(
                    output_dir / f"disparity_{int(index):05d}.npy",
                    refined[0, 0].cpu().numpy().astype(np.float32),
                )
            print(f"{clip_dir.name} refined", flush=True)


if __name__ == "__main__":
    main()
