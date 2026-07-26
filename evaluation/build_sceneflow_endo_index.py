"""Select complete SceneFlow sequences with endoscopy-like disparity statistics.

Middlebury and the SCARED training split have nearly identical normalized
disparity medians and upper tails. This script uses their averaged distribution
as a fixed target, ranks SceneFlow sequences by log-quantile distance, and
writes a portable list of sequence directories. Training still samples
contiguous clips from the selected sequences, preserving video supervision.
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from glob import glob

import numpy as np

from stereoanyvideo.datasets.frame_utils import readPFM


DEFAULT_TARGET = [0.0335, 0.0525, 0.0718, 0.0844]
QUANTILES = [0.1, 0.5, 0.9, 0.99]


def find_sequences(root, dstype, datasets):
    patterns = {
        "things": f"FlyingThings3D/{dstype}/TRAIN/*/*/left",
        "monkaa": f"Monkaa/{dstype}/*/left",
        "driving": f"Driving/{dstype}/*/*/*/left",
    }
    sequences = []
    for dataset in datasets:
        sequences.extend(glob(os.path.join(root, patterns[dataset])))
    return sorted(sequences)


def disparity_paths(sequence, dstype):
    disparity_dir = sequence.replace(
        f"{os.sep}{dstype}{os.sep}", f"{os.sep}disparity{os.sep}"
    )
    return sorted(glob(os.path.join(disparity_dir, "*.pfm")))


def sequence_quantiles(paths, frames_per_sequence, stride):
    indices = np.linspace(
        0, len(paths) - 1, min(frames_per_sequence, len(paths)), dtype=int
    )
    samples = []
    width = None
    for index in indices:
        disparity = readPFM(paths[index]).astype(np.float32)
        width = disparity.shape[1]
        values = disparity[::stride, ::stride].reshape(-1)
        samples.append(values[np.isfinite(values) & (values > 0)] / width)
    return np.quantile(np.concatenate(samples), QUANTILES)


def describe_sequence(task):
    sequence, root, dstype, frames_per_sequence, stride, target = task
    paths = disparity_paths(sequence, dstype)
    if not paths:
        return None
    quantiles = sequence_quantiles(paths, frames_per_sequence, stride)
    # The median and upper tail describe the near, high-disparity geometry of
    # interest. The lower tail is often synthetic background behind the scene.
    score = float(np.mean(np.abs(np.log(quantiles[1:] / target[1:]))))
    return {
        "sequence": os.path.relpath(sequence, root),
        "quantiles": quantiles.tolist(),
        "score": score,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["things", "monkaa", "driving"],
        default=["things", "monkaa", "driving"],
    )
    parser.add_argument("--dstype", default="frames_finalpass")
    parser.add_argument("--keep_fraction", type=float, default=0.15)
    parser.add_argument("--frames_per_sequence", type=int, default=3)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--target",
        nargs=4,
        type=float,
        default=DEFAULT_TARGET,
        metavar=("P10", "P50", "P90", "P99"),
    )
    args = parser.parse_args()

    if not 0 < args.keep_fraction <= 1:
        parser.error("--keep_fraction must be in (0, 1]")

    target = np.asarray(args.target, dtype=np.float64)
    sequences = find_sequences(args.root, args.dstype, args.datasets)
    tasks = [
        (
            sequence,
            args.root,
            args.dstype,
            args.frames_per_sequence,
            args.stride,
            target,
        )
        for sequence in sequences
    ]
    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for index, record in enumerate(executor.map(describe_sequence, tasks), 1):
            if record is not None:
                records.append(record)
            if index % 100 == 0 or index == len(tasks):
                print(f"Scanned {index}/{len(tasks)} sequences", flush=True)

    records.sort(key=lambda record: (record["score"], record["sequence"]))
    keep = max(1, int(round(len(records) * args.keep_fraction)))
    selected = records[:keep]
    output = {
        "target_normalized_disparity_quantiles": dict(
            zip(["p10", "p50", "p90", "p99"], args.target)
        ),
        "quantile_distance": "mean_absolute_log_ratio_p50_p90_p99",
        "keep_fraction": args.keep_fraction,
        "num_sequences": len(records),
        "num_selected_sequences": len(selected),
        "selected_sequences": [record["sequence"] for record in selected],
        "records": records,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as file:
        json.dump(output, file, indent=2)

    selected_quantiles = np.asarray(
        [record["quantiles"] for record in selected]
    )
    print(f"Selected {keep}/{len(records)} complete sequences")
    print(
        "Selected mean normalized quantiles:",
        np.mean(selected_quantiles, axis=0).round(4).tolist(),
    )
    print(f"Score cutoff: {selected[-1]['score']:.6f}")


if __name__ == "__main__":
    main()
