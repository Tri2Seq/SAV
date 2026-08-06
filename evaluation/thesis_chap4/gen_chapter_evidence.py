"""Generate real-data evidence figures for Thesis Chapter 4."""

from __future__ import annotations

import argparse
import gc
import json
import tarfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

from paper_plot_style import configure, ensure_parent


SCARED_SCALE = 128.0
CLIPS = [f"d{dataset}k{keyframe}" for dataset in (8, 9) for keyframe in range(4)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def clip_dir(root: Path, clip: str) -> Path:
    return root / f"dataset_{clip[1]}" / f"keyframe_{clip[3]}"


def load_poses(path: Path, count: int = 20) -> list[np.ndarray]:
    poses = []
    with tarfile.open(path, "r:gz") as archive:
        for index in range(count):
            member = archive.extractfile(f"frame_data{index:06d}.json")
            if member is None:
                raise RuntimeError(f"Missing pose {index} in {path}")
            poses.append(
                np.asarray(
                    json.loads(member.read())["camera-pose"], dtype=np.float64
                )
            )
    return poses


def motion_statistics(poses: list[np.ndarray]) -> tuple[float, float, float]:
    translation = 0.0
    rotation = 0.0
    for first, second in zip(poses[:-1], poses[1:]):
        relative = np.linalg.inv(first) @ second
        translation += float(np.linalg.norm(relative[:3, 3]))
        trace = np.clip((np.trace(relative[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
        rotation += float(np.degrees(np.arccos(trace)))
    endpoint = float(
        np.linalg.norm((np.linalg.inv(poses[0]) @ poses[-1])[:3, 3])
    )
    return translation, rotation, endpoint


def load_rgb(data: Path, index: int, side: str = "left") -> np.ndarray:
    image = cv2.imread(
        str(data / f"{side}_rectified" / f"{index:06d}.png")
    )
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_gt(data: Path, index: int) -> np.ndarray:
    return (
        cv2.imread(
            str(data / "disparity" / f"{index:06d}.png"),
            cv2.IMREAD_UNCHANGED,
        ).astype(np.float32)
        / SCARED_SCALE
    )


def resize_disparity(disparity: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    disparity = disparity.astype(np.float32).squeeze()
    if disparity.shape == shape:
        return disparity
    source_width = disparity.shape[1]
    disparity = cv2.resize(
        disparity, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR
    )
    return disparity * shape[1] / source_width


def load_npy(directory: Path, index: int, shape: tuple[int, int]) -> np.ndarray:
    return resize_disparity(
        np.load(directory / f"disparity_{index:05d}.npy"), shape
    )


def method_directories(args: argparse.Namespace, clip: str) -> dict[str, Path]:
    dataset, keyframe = clip[1], clip[3]
    cached_name = f"d{dataset}_k{keyframe}"
    return {
        "IGEV++": args.repo
        / "predictions/igev_plusplus/middlebury"
        / cached_name,
        "MonSter": Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/"
            "SCARED_metric_predictions/monster_mixall_20"
        )
        / f"dataset_{dataset}"
        / f"keyframe_{keyframe}",
        "BiDAStereo": args.repo
        / "predictions/bidastereo/sceneflow"
        / cached_name,
        "SAV": args.repo / "predictions/sav_base_test" / cached_name,
        "LAS2-S": Path("/dev/shm/las2_final/s_current") / clip,
        "ST-AKMM": Path("/dev/shm/las2_explore/final_flexsurface/kmm") / clip,
    }


def load_method(
    name: str, directory: Path, index: int, shape: tuple[int, int]
) -> np.ndarray:
    if name == "MonSter":
        raw = cv2.imread(
            str(directory / f"{index:06d}.png"), cv2.IMREAD_UNCHANGED
        ).astype(np.float32)
        return resize_disparity(raw / 256.0, shape)
    return load_npy(directory, index, shape)


def format_axis(ax: plt.Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def add_row_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.025,
        0.5,
        label,
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=8.2,
        fontweight="bold" if label == "ST-AKMM" else "normal",
    )


def make_motion_figure(
    args: argparse.Namespace, stats: dict[str, tuple[float, float, float]]
) -> None:
    clips = sorted(CLIPS, key=lambda item: stats[item][0], reverse=True)
    x = np.arange(len(clips))
    translations = [stats[clip][0] for clip in clips]
    rotations = [stats[clip][1] for clip in clips]
    fig, left = plt.subplots(figsize=(8.4, 3.3))
    right = left.twinx()
    left.bar(x - 0.19, translations, width=0.38, color="#177E89", label="Path length")
    right.bar(x + 0.19, rotations, width=0.38, color="#D95D39", label="Rotation")
    left.set_xticks(x, clips)
    left.set_ylabel("Translation path (mm)")
    right.set_ylabel("Rotation path (deg)")
    left.grid(axis="y", alpha=0.22)
    handles = left.containers + right.containers
    left.legend(handles, ["Translation path", "Rotation path"], ncol=2, loc="upper right")
    fig.tight_layout()
    output = args.output_dir / "fig_ch4_motion_ranking.pdf"
    ensure_parent(output)
    fig.savefig(output)
    plt.close(fig)


def clip_metrics(
    args: argparse.Namespace, clip: str
) -> tuple[float, float, float, float]:
    data = clip_dir(args.data_root, clip) / "data"
    current_dir = Path("/dev/shm/las2_final/s_current") / clip
    proposed_dir = Path("/dev/shm/las2_explore/final_flexsurface/kmm") / clip
    current_epe, proposed_epe = [], []
    current_bad2, proposed_bad2 = [], []
    for index in range(20):
        gt = load_gt(data, index)
        valid = gt > 0
        current = load_npy(current_dir, index, gt.shape)
        proposed = load_npy(proposed_dir, index, gt.shape)
        current_error = np.abs(current[valid] - gt[valid])
        proposed_error = np.abs(proposed[valid] - gt[valid])
        current_epe.append(float(current_error.mean()))
        proposed_epe.append(float(proposed_error.mean()))
        current_bad2.append(float((current_error > 2).mean() * 100))
        proposed_bad2.append(float((proposed_error > 2).mean() * 100))
    return (
        float(np.mean(current_epe)),
        float(np.mean(proposed_epe)),
        float(np.mean(current_bad2)),
        float(np.mean(proposed_bad2)),
    )


def make_data_characteristics(args: argparse.Namespace) -> None:
    samples = []
    coverages = []
    medians = []
    for clip in CLIPS:
        values = []
        valid_count, pixel_count = 0, 0
        data = clip_dir(args.data_root, clip) / "data"
        for index in range(20):
            gt = load_gt(data, index)
            valid = gt > 0
            values.append(gt[valid])
            valid_count += int(valid.sum())
            pixel_count += int(valid.size)
        values = np.concatenate(values)
        stride = max(1, len(values) // 20000)
        samples.append(values[::stride])
        coverages.append(100.0 * valid_count / pixel_count)
        medians.append(float(np.median(values)))

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.55), gridspec_kw={"wspace": 0.32})
    parts = axes[0].violinplot(
        samples,
        positions=np.arange(len(CLIPS)),
        showmedians=True,
        showextrema=False,
        widths=0.8,
    )
    for body in parts["bodies"]:
        body.set_facecolor("#177E89")
        body.set_edgecolor("#177E89")
        body.set_alpha(0.55)
    parts["cmedians"].set_color("#D95D39")
    axes[0].set_xticks(np.arange(len(CLIPS)), CLIPS, rotation=35)
    axes[0].set_ylabel("GT disparity (px)")
    axes[0].set_title("Macro-scale disparity distribution")
    axes[0].grid(axis="y", alpha=0.2)

    bars = axes[1].bar(
        np.arange(len(CLIPS)), coverages, color="#F4A261", edgecolor="#30343F", linewidth=0.4
    )
    axes[1].set_xticks(np.arange(len(CLIPS)), CLIPS, rotation=35)
    axes[1].set_ylabel("Valid GT pixels (%)")
    axes[1].set_title("Sparse ground-truth coverage")
    axes[1].grid(axis="y", alpha=0.2)
    for bar, value in zip(bars, coverages):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.5,
            rotation=90,
        )
    fig.tight_layout()
    output = args.output_dir / "fig_ch4_data_characteristics.pdf"
    ensure_parent(output)
    fig.savefig(output)
    plt.close(fig)
    print(
        "Median disparity:",
        ", ".join(f"{clip}={value:.2f}" for clip, value in zip(CLIPS, medians)),
        flush=True,
    )
    print(
        "GT coverage:",
        ", ".join(f"{clip}={value:.3f}%" for clip, value in zip(CLIPS, coverages)),
        flush=True,
    )


def make_motion_gain_figure(
    args: argparse.Namespace, stats: dict[str, tuple[float, float, float]]
) -> None:
    metrics = {clip: clip_metrics(args, clip) for clip in CLIPS}
    translation = np.asarray([stats[clip][0] for clip in CLIPS])
    rotation = np.asarray([stats[clip][1] for clip in CLIPS])
    epe_gain = np.asarray(
        [100.0 * (metrics[clip][0] - metrics[clip][1]) / metrics[clip][0] for clip in CLIPS]
    )
    bad2_gain = np.asarray(
        [100.0 * (metrics[clip][2] - metrics[clip][3]) / metrics[clip][2] for clip in CLIPS]
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.55), gridspec_kw={"wspace": 0.28})
    for ax, x, xlabel in [
        (axes[0], translation, "Translation path (mm)"),
        (axes[1], rotation, "Rotation path (deg)"),
    ]:
        scatter = ax.scatter(
            x,
            epe_gain,
            c=bad2_gain,
            cmap="viridis",
            vmin=min(0, float(bad2_gain.min())),
            vmax=float(bad2_gain.max()),
            s=62,
            edgecolor="white",
            linewidth=0.7,
        )
        ax.axhline(0, color="#D95D39", lw=1.0, ls="--")
        for clip, px, py in zip(CLIPS, x, epe_gain):
            ax.annotate(clip, (px, py), xytext=(3, 3), textcoords="offset points", fontsize=7)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("EPE reduction (%)")
        ax.grid(alpha=0.2)
    bar = fig.colorbar(scatter, ax=axes, fraction=0.025, pad=0.03)
    bar.set_label("Bad2 reduction (%)")
    output = args.output_dir / "fig_ch4_motion_gain.pdf"
    ensure_parent(output)
    fig.savefig(output)
    plt.close(fig)


def make_method_comparison(
    args: argparse.Namespace, clip: str, frames: list[int]
) -> None:
    data = clip_dir(args.data_root, clip) / "data"
    methods = method_directories(args, clip)
    row_names = ["RGB", "GT", *methods.keys()]
    gt_frames = [load_gt(data, index) for index in frames]
    valid_values = np.concatenate([gt[gt > 0] for gt in gt_frames])
    low, high = np.percentile(valid_values, [1, 99])

    fig = plt.figure(figsize=(8.25, 10.7))
    grid = GridSpec(
        len(row_names),
        len(frames) + 1,
        figure=fig,
        width_ratios=[1] * len(frames) + [0.035],
        wspace=0.018,
        hspace=0.035,
        left=0.115,
        right=0.93,
        top=0.975,
        bottom=0.02,
    )
    image = None
    for row, name in enumerate(row_names):
        for column, index in enumerate(frames):
            ax = fig.add_subplot(grid[row, column])
            gt = gt_frames[column]
            valid = gt > 0
            if name == "RGB":
                panel = load_rgb(data, index)
                ax.imshow(panel, aspect="auto")
            elif name == "GT":
                panel = np.ma.masked_where(~valid, gt)
                image = ax.imshow(
                    panel, cmap="turbo", vmin=low, vmax=high, aspect="auto"
                )
            else:
                prediction = load_method(
                    name, methods[name], index, gt.shape
                )
                image = ax.imshow(
                    prediction, cmap="turbo", vmin=low, vmax=high, aspect="auto"
                )
            format_axis(ax)
            if column == 0:
                add_row_label(ax, name)
            if row == 0:
                ax.set_title(f"$t={index}$", fontsize=9, pad=2)

    color_axis = fig.add_subplot(grid[1:, -1])
    bar = fig.colorbar(image, cax=color_axis)
    bar.set_label("Disparity (px)")
    output = args.output_dir / f"fig_ch4_all_methods_{clip}.png"
    ensure_parent(output)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def make_error_comparison(
    args: argparse.Namespace, clips: list[str], frame: int = 19
) -> None:
    method_names = list(method_directories(args, clips[0]).keys())
    fig = plt.figure(figsize=(9.5, 4.9))
    grid = GridSpec(
        len(clips),
        len(method_names) + 2,
        figure=fig,
        width_ratios=[1] * (len(method_names) + 1) + [0.04],
        wspace=0.025,
        hspace=0.06,
        left=0.06,
        right=0.94,
        top=0.91,
        bottom=0.04,
    )
    error_image = None
    for row, clip in enumerate(clips):
        data = clip_dir(args.data_root, clip) / "data"
        gt = load_gt(data, frame)
        valid = gt > 0
        methods = method_directories(args, clip)
        rgb_axis = fig.add_subplot(grid[row, 0])
        rgb_axis.imshow(load_rgb(data, frame), aspect="auto")
        format_axis(rgb_axis)
        add_row_label(rgb_axis, clip)
        if row == 0:
            rgb_axis.set_title("RGB", fontsize=8.5)
        for column, name in enumerate(method_names, start=1):
            ax = fig.add_subplot(grid[row, column])
            prediction = load_method(name, methods[name], frame, gt.shape)
            error = np.ma.masked_where(~valid, np.abs(prediction - gt))
            background = load_rgb(data, frame).astype(np.float32) / 255.0
            ax.imshow(background * 0.28, aspect="auto")
            error_image = ax.imshow(
                error,
                cmap="magma",
                vmin=0.0,
                vmax=4.0,
                aspect="auto",
                interpolation="nearest",
            )
            format_axis(ax)
            if row == 0:
                ax.set_title(name, fontsize=8.2)
    color_axis = fig.add_subplot(grid[:, -1])
    bar = fig.colorbar(error_image, cax=color_axis)
    bar.set_label("$|e_d|$ (px)")
    output = args.output_dir / "fig_ch4_high_motion_errors.png"
    ensure_parent(output)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def calibration_matrix(calibration: dict, name: str) -> np.ndarray:
    entry = calibration[name]
    return np.asarray(entry["data"], dtype=np.float64).reshape(
        entry["rows"], entry["cols"]
    )


def make_geometry_figure(
    args: argparse.Namespace,
    clip: str,
    poses: list[np.ndarray],
    frame: int = 12,
) -> None:
    keyframe = clip_dir(args.data_root, clip)
    data = keyframe / "data"
    calibration = json.loads((keyframe / "stereo_calib.json").read_text())
    projection_left = calibration_matrix(calibration, "P1")
    projection_right = calibration_matrix(calibration, "P2")
    fb = -projection_right[0, 3]
    gt = load_gt(data, frame)
    valid = gt > 0
    target = np.percentile(gt[valid], 82)
    yy, xx = np.where(valid & (np.abs(gt - target) < 0.15))
    pick = len(xx) // 2
    x_left, y = int(xx[pick]), int(yy[pick])
    disparity = float(gt[y, x_left])
    x_right = int(round(x_left - disparity))
    crop_width, crop_height = 230, 170
    x0 = int(np.clip(x_left - crop_width // 2, 0, gt.shape[1] - crop_width))
    y0 = int(np.clip(y - crop_height // 2, 0, gt.shape[0] - crop_height))
    right_x0 = int(
        np.clip(x_right - crop_width // 2, 0, gt.shape[1] - crop_width)
    )
    left = load_rgb(data, frame)[y0 : y0 + crop_height, x0 : x0 + crop_width]
    right = load_rgb(data, frame)[
        y0 : y0 + crop_height, right_x0 : right_x0 + crop_width
    ]

    fig = plt.figure(figsize=(10.2, 3.65))
    grid = GridSpec(1, 3, figure=fig, width_ratios=[1.65, 1.0, 1.05], wspace=0.34)
    stereo_grid = grid[0].subgridspec(1, 2, wspace=0.03)
    for column, (image, point_x, title) in enumerate(
        [
            (left, x_left - x0, "Left rectified"),
            (right, x_right - right_x0, "Right rectified"),
        ]
    ):
        ax = fig.add_subplot(stereo_grid[0, column])
        ax.imshow(image)
        ax.axhline(y - y0, color="#F4D35E", linewidth=0.8)
        ax.scatter(
            [point_x],
            [y - y0],
            s=36,
            facecolors="none",
            edgecolors="#E63946",
            linewidths=1.4,
        )
        ax.set_title(title, fontsize=8.5)
        format_axis(ax)
    stereo_ax = fig.add_subplot(grid[0])
    stereo_ax.patch.set_alpha(0)
    stereo_ax.axis("off")
    stereo_ax.text(
        0.5,
        -0.09,
        f"Measured disparity: {disparity:.1f} px",
        transform=stereo_ax.transAxes,
        ha="center",
        fontsize=8.2,
    )

    curve_axis = fig.add_subplot(grid[1])
    disparity_axis = np.linspace(
        max(1.0, np.percentile(gt[valid], 1)),
        np.percentile(gt[valid], 99),
        300,
    )
    curve_axis.plot(disparity_axis, fb / disparity_axis, color="#177E89", lw=2)
    curve_axis.scatter([disparity], [fb / disparity], color="#E63946", s=25, zorder=3)
    curve_axis.set_xlabel("Disparity $d$ (px)")
    curve_axis.set_ylabel("Depth $z=f_xB/d$ (mm)")
    curve_axis.set_title("Metric stereo calibration", fontsize=9)
    curve_axis.grid(alpha=0.22)

    trajectory_axis = fig.add_subplot(grid[2])
    origins = np.asarray(
        [(np.linalg.inv(poses[0]) @ pose)[:3, 3] for pose in poses]
    )
    trajectory_axis.plot(
        origins[:, 0], origins[:, 2], "-o", ms=2.8, lw=1.4, color="#177E89"
    )
    trajectory_axis.scatter(
        origins[0, 0], origins[0, 2], marker="s", color="#F4A261", label="$t=0$"
    )
    trajectory_axis.scatter(
        origins[-1, 0], origins[-1, 2], marker="*", color="#E63946", label="$t=19$"
    )
    trajectory_axis.set_xlabel("$x$ (mm)")
    trajectory_axis.set_ylabel("$z$ (mm)")
    trajectory_axis.set_title(f"Measured camera trajectory ({clip})", fontsize=9)
    trajectory_axis.axis("equal")
    trajectory_axis.grid(alpha=0.22)
    trajectory_axis.legend(fontsize=7.5, loc="best")
    fig.tight_layout()
    output = args.output_dir / "fig_ch4_metric_geometry.png"
    ensure_parent(output)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def window_score_maps(
    left: np.ndarray, gt: np.ndarray, other: np.ndarray
) -> dict[str, tuple[int, int]]:
    gray = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gradient = cv2.magnitude(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0),
        cv2.Sobel(gray, cv2.CV_32F, 0, 1),
    )
    texture = cv2.boxFilter(gradient, -1, (71, 71), normalize=True)
    highlight = cv2.boxFilter(
        (gray > 240).astype(np.float32), -1, (71, 71), normalize=True
    )
    motion = cv2.boxFilter(
        np.mean(np.abs(left.astype(np.float32) - other.astype(np.float32)), axis=2),
        -1,
        (71, 71),
        normalize=True,
    )
    disparity = cv2.boxFilter(gt, -1, (71, 71), normalize=True)
    interior = np.zeros_like(gt, dtype=bool)
    interior[80:-80, 120:-120] = True
    valid = interior & (gt > 0)

    def point(score: np.ndarray, maximize: bool) -> tuple[int, int]:
        values = np.where(valid, score, -np.inf if maximize else np.inf)
        y, x = np.unravel_index(
            np.argmax(values) if maximize else np.argmin(values), values.shape
        )
        return int(x), int(y)

    return {
        "Low texture": point(texture, False),
        "Specular highlight": point(highlight, True),
        "Large disparity": point(disparity, True),
        "Large image motion": point(motion, True),
    }


def matching_cost(
    left_gray: np.ndarray,
    right_gray: np.ndarray,
    x: int,
    y: int,
    gt_disparity: float,
) -> tuple[np.ndarray, np.ndarray]:
    radius = 5
    max_disparity = min(160, x - radius - 1)
    disparities = np.arange(max_disparity + 1)
    source = left_gray[
        y - radius : y + radius + 1, x - radius : x + radius + 1
    ].astype(np.float32)
    costs = []
    for disparity in disparities:
        target_x = x - disparity
        target = right_gray[
            y - radius : y + radius + 1,
            target_x - radius : target_x + radius + 1,
        ].astype(np.float32)
        costs.append(np.mean(np.abs(source - target)))
    costs = np.asarray(costs)
    scale = np.percentile(costs, 95) - costs.min() + 1e-6
    return disparities, (costs - costs.min()) / scale


def make_failure_figure(
    args: argparse.Namespace, clip: str, frame: int = 19
) -> None:
    data = clip_dir(args.data_root, clip) / "data"
    left = load_rgb(data, frame)
    right = load_rgb(data, frame, "right")
    first = load_rgb(data, 0)
    gt = load_gt(data, frame)
    points = window_score_maps(left, gt, first)
    left_gray = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
    right_gray = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)

    fig = plt.figure(figsize=(10.5, 5.25))
    grid = GridSpec(2, 4, figure=fig, height_ratios=[1.0, 0.72], hspace=0.28, wspace=0.25)
    for column, (name, (x, y)) in enumerate(points.items()):
        radius = 72
        crop = left[y - radius : y + radius, x - radius : x + radius]
        ax = fig.add_subplot(grid[0, column])
        ax.imshow(crop)
        ax.set_title(name, fontsize=9)
        format_axis(ax)
        cost_axis = fig.add_subplot(grid[1, column])
        disparities, costs = matching_cost(
            left_gray, right_gray, x, y, float(gt[y, x])
        )
        cost_axis.plot(disparities, costs, color="#177E89", lw=1.4)
        cost_axis.axvline(
            gt[y, x], color="#E63946", ls="--", lw=1.2, label="GT"
        )
        cost_axis.set_xlabel("Candidate disparity (px)", fontsize=7.5)
        cost_axis.set_ylabel("Normalized SAD", fontsize=7.5)
        cost_axis.tick_params(labelsize=7)
        cost_axis.grid(alpha=0.2)
        if column == 0:
            cost_axis.legend(fontsize=7)
    fig.suptitle(
        f"Observed endoscopic matching conditions: {clip}, $t={frame}$",
        fontsize=10.5,
        y=0.99,
    )
    output = args.output_dir / "fig_ch4_endoscopic_failure_modes.png"
    ensure_parent(output)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def make_system_figure(
    args: argparse.Namespace, clip: str, frame: int = 19
) -> None:
    data = clip_dir(args.data_root, clip) / "data"
    gt = load_gt(data, frame)
    anchor_rgb = load_rgb(data, 0)
    current_rgb = load_rgb(data, frame)
    anchor = load_npy(
        Path("/dev/shm/las2_explore/final_flexsurface/anchor") / clip, 0, gt.shape
    )
    current = load_npy(
        Path("/dev/shm/las2_final/s_current") / clip, frame, gt.shape
    )
    fused = load_npy(
        Path("/dev/shm/las2_explore/final_flexsurface/kmm") / clip,
        frame,
        gt.shape,
    )
    support = np.abs(fused - current) > 1e-4
    valid_values = gt[gt > 0]
    low, high = np.percentile(valid_values, [1, 99])

    panels = [
        ("Anchor RGB\n$t=0$", anchor_rgb, None),
        ("Surface-adapted L anchor\nmetric disparity", anchor, "turbo"),
        ("SE(3) projection\n+ z-buffer", support, "gray"),
        (f"Current RGB\n$t={frame}$", current_rgb, None),
        ("LAS2-S current\nobservation", current, "turbo"),
        ("ST-AKMM metric\nvideo output", fused, "turbo"),
    ]
    fig = plt.figure(figsize=(11.2, 4.0))
    grid = GridSpec(
        2,
        3,
        figure=fig,
        wspace=0.12,
        hspace=0.32,
        left=0.025,
        right=0.975,
        top=0.91,
        bottom=0.06,
    )
    for index, (title, panel, cmap) in enumerate(panels):
        ax = fig.add_subplot(grid[index // 3, index % 3])
        if cmap is None:
            ax.imshow(panel, aspect="auto")
        elif title.startswith("SE"):
            ax.imshow(panel, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        else:
            ax.imshow(panel, cmap=cmap, vmin=low, vmax=high, aspect="auto")
        ax.set_title(title, fontsize=8.8, pad=3)
        format_axis(ax)
    arrow_axis = fig.add_axes([0, 0, 1, 1], frameon=False)
    arrow_axis.set_axis_off()
    for start, end in [
        ((0.305, 0.70), (0.365, 0.70)),
        ((0.635, 0.70), (0.695, 0.70)),
        ((0.305, 0.255), (0.365, 0.255)),
        ((0.635, 0.255), (0.695, 0.255)),
        ((0.83, 0.44), (0.83, 0.52)),
    ]:
        arrow_axis.annotate(
            "",
            xy=end,
            xytext=start,
            xycoords="figure fraction",
            arrowprops=dict(arrowstyle="->", lw=1.4, color="#30343F"),
        )
    output = args.output_dir / "fig_ch4_system_overview.png"
    ensure_parent(output)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    configure()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pose_map = {
        clip: load_poses(
            clip_dir(args.raw_root, clip) / "data" / "frame_data.tar.gz"
        )
        for clip in CLIPS
    }
    stats = {clip: motion_statistics(poses) for clip, poses in pose_map.items()}
    ranked = sorted(CLIPS, key=lambda item: stats[item][0], reverse=True)
    print("Motion ranking (translation path, rotation path, endpoint):")
    for clip in ranked:
        print(clip, *(f"{value:.4f}" for value in stats[clip]))

    selected = ranked[:2]
    comparison_clips = selected + [
        max(CLIPS, key=lambda item: stats[item][2]),
        max(CLIPS, key=lambda item: stats[item][1]),
        "d9k3",
    ]
    comparison_clips = list(dict.fromkeys(comparison_clips))
    make_motion_figure(args, stats)
    make_data_characteristics(args)
    make_motion_gain_figure(args, stats)
    gc.collect()
    for clip in comparison_clips:
        print(f"Rendering all-method comparison: {clip}", flush=True)
        make_method_comparison(args, clip, [0, 6, 12, 19])
        gc.collect()
    print("Rendering error comparison", flush=True)
    make_error_comparison(args, selected)
    gc.collect()
    print("Rendering metric geometry", flush=True)
    make_geometry_figure(args, selected[0], pose_map[selected[0]])
    gc.collect()
    print("Rendering observed failure modes", flush=True)
    make_failure_figure(args, selected[0])
    gc.collect()
    print("Rendering system execution trace", flush=True)
    make_system_figure(args, selected[0])


if __name__ == "__main__":
    main()
