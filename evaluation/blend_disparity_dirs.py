"""Blend two disparity prediction directories with one frozen scalar weight."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", type=Path, required=True)
    parser.add_argument("--candidate_dir", type=Path, required=True)
    parser.add_argument("--weight", type=float, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for base_path in sorted(args.base_dir.glob("disparity_*.npy")):
        base = np.load(base_path).astype(np.float32)
        candidate = np.load(args.candidate_dir / base_path.name).astype(np.float32)
        output = base + args.weight * (candidate - base)
        np.save(args.output_dir / base_path.name, output.astype(np.float32))


if __name__ == "__main__":
    main()
