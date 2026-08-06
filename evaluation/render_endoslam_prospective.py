"""Render a deterministic calibrated endoscopic stereo trajectory."""

from __future__ import annotations

import argparse
import io
import json
import os
import tarfile
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import numpy as np
import pyrender
import trimesh


def matrix_payload(value: np.ndarray) -> dict:
    return {
        "type_id": "opencv-matrix",
        "rows": value.shape[0],
        "cols": value.shape[1],
        "dt": "d",
        "data": value.reshape(-1).tolist(),
    }


def camera_pose(center: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    forward = target - center
    forward /= np.linalg.norm(forward)
    z_axis = -forward
    x_axis = np.cross(up, z_axis)
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.cross(np.array((1.0, 0.0, 0.0)), z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    pose = np.eye(4)
    pose[:3, :3] = np.stack((x_axis, y_axis, z_axis), axis=1)
    pose[:3, 3] = center
    return pose


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trajectory", type=int, choices=(0, 1), required=True)
    parser.add_argument("--frames", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    width, height = 640, 360
    fx = fy = 338.0
    cx, cy = width / 2, height / 2
    baseline_mm = 4.4

    mesh = trimesh.load(args.mesh, process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    normalized = (vertices - mesh.bounds[0]) / np.maximum(mesh.extents, 1e-6)
    target_xy = ((0.38, 0.42), (0.62, 0.58))[args.trajectory]
    score = (
        (normalized[:, 0] - target_xy[0]) ** 2
        + (normalized[:, 1] - target_xy[1]) ** 2
        - 0.05 * normalized[:, 2]
    )
    vertex_index = int(np.argmin(score))
    target = vertices[vertex_index]
    normal = np.array(mesh.vertex_normals[vertex_index], dtype=np.float64, copy=True)
    if normal[2] < 0:
        normal = -normal
    normal /= np.linalg.norm(normal)
    tangent_x = np.cross(normal, np.array((0.0, 1.0, 0.0)))
    if np.linalg.norm(tangent_x) < 1e-6:
        tangent_x = np.cross(normal, np.array((1.0, 0.0, 0.0)))
    tangent_x /= np.linalg.norm(tangent_x)
    tangent_y = np.cross(normal, tangent_x)
    tangent_y /= np.linalg.norm(tangent_y)

    coordinates = vertices.astype(np.float32)
    texture = (
        0.45 * np.sin(0.47 * coordinates[:, 0] + 0.18 * coordinates[:, 1])
        + 0.30 * np.sin(0.71 * coordinates[:, 1] - 0.29 * coordinates[:, 2])
        + 0.25 * np.sin(1.07 * coordinates[:, 0] + 0.43 * coordinates[:, 2])
    )
    vessels = np.exp(
        -(
            np.sin(
                0.085 * coordinates[:, 0]
                + 0.127 * coordinates[:, 1]
                + 0.057 * coordinates[:, 2]
            )
            / 0.08
        )
        ** 2
    )
    tone = np.clip(0.92 + 0.28 * texture - 0.42 * vessels, 0.30, 1.15)
    colors = np.empty((len(coordinates), 4), dtype=np.uint8)
    colors[:, :3] = np.clip(
        tone[:, None] * np.array((220.0, 104.0, 94.0)), 0, 255
    ).astype(np.uint8)
    colors[:, 3] = 255
    mesh.visual.vertex_colors = colors

    render_mesh = pyrender.Mesh.from_trimesh(mesh, smooth=True)
    for primitive in render_mesh.primitives:
        primitive.material.baseColorFactor = np.ones(4)
        primitive.material.metallicFactor = 0.0
        primitive.material.roughnessFactor = 0.24
        primitive.material.doubleSided = True

    scene = pyrender.Scene(
        bg_color=(8, 4, 4, 255),
        ambient_light=(0.30, 0.16, 0.15),
    )
    scene.add(render_mesh)
    camera = pyrender.IntrinsicsCamera(fx, fy, cx, cy, znear=1.0, zfar=300.0)
    camera_node = scene.add(camera, pose=np.eye(4))
    main_light = pyrender.PointLight(
        color=np.array((1.0, 0.76, 0.66)), intensity=1600.0
    )
    main_light_node = scene.add(main_light, pose=np.eye(4))
    side_light = pyrender.PointLight(
        color=np.array((0.70, 0.82, 1.0)), intensity=900.0
    )
    side_light_node = scene.add(side_light, pose=np.eye(4))
    renderer = pyrender.OffscreenRenderer(width, height)

    for side in ("left", "right"):
        (args.output / f"data/{side}_rectified").mkdir(parents=True, exist_ok=True)
    (args.output / "data/disparity").mkdir(parents=True, exist_ok=True)
    (args.output / "gt_disparity").mkdir(parents=True, exist_ok=True)
    (args.output / "gt_depth_mm").mkdir(parents=True, exist_ok=True)
    (args.output / "raw/data").mkdir(parents=True, exist_ok=True)

    opengl_to_opencv = np.diag((1.0, -1.0, -1.0, 1.0))
    poses_c2w = []
    frame_records = []
    valid_coverages = []
    disparity_consistency = []
    for index in range(args.frames):
        phase = index / max(args.frames - 1, 1)
        if args.trajectory == 0:
            offset = tangent_x * (phase - 0.5) * 8.0
            offset += tangent_y * np.sin(np.pi * phase) * 1.5
            distance = 36.0 - 4.0 * phase
        else:
            offset = tangent_y * (phase - 0.5) * 8.0
            offset += tangent_x * np.sin(np.pi * phase) * 2.0
            distance = 34.0 + 2.0 * np.sin(2.0 * np.pi * phase)
        center = target + normal * distance + offset
        look_at = target + 0.15 * offset
        left_pose_gl = camera_pose(center, look_at, tangent_y)
        right_pose_gl = left_pose_gl.copy()
        right_pose_gl[:3, 3] += left_pose_gl[:3, 0] * baseline_mm

        main_light.intensity = 1200.0 + 900.0 * np.sin(np.pi * phase) ** 2
        side_light.intensity = 700.0 + 500.0 * np.sin(
            2.0 * np.pi * phase + args.trajectory * np.pi / 2
        ) ** 2
        rendered = []
        for pose in (left_pose_gl, right_pose_gl):
            scene.set_pose(camera_node, pose)
            main_pose = pose.copy()
            main_pose[:3, 3] += pose[:3, 0] * (3.0 * np.sin(2 * np.pi * phase))
            scene.set_pose(main_light_node, main_pose)
            side_pose = pose.copy()
            side_pose[:3, 3] += pose[:3, 0] * 16.0 + pose[:3, 1] * 7.0
            scene.set_pose(side_light_node, side_pose)
            rendered.append(renderer.render(scene))

        (left_color, left_depth), (right_color, right_depth) = rendered
        left_valid = left_depth > 0
        right_valid = right_depth > 0
        left_color = cv2.inpaint(
            left_color, (~left_valid).astype(np.uint8), 3, cv2.INPAINT_TELEA
        )
        right_color = cv2.inpaint(
            right_color, (~right_valid).astype(np.uint8), 3, cv2.INPAINT_TELEA
        )
        disparity = np.zeros_like(left_depth, dtype=np.float32)
        disparity[left_valid] = fx * baseline_mm / left_depth[left_valid]
        reconstructed = fx * baseline_mm / np.maximum(left_depth, 1e-6)
        disparity_consistency.append(
            float(np.max(np.abs(disparity[left_valid] - reconstructed[left_valid])))
        )
        valid_coverages.append(float(left_valid.mean()))

        cv2.imwrite(
            str(args.output / f"data/left_rectified/{index:06d}.png"),
            cv2.cvtColor(left_color, cv2.COLOR_RGB2BGR),
        )
        cv2.imwrite(
            str(args.output / f"data/right_rectified/{index:06d}.png"),
            cv2.cvtColor(right_color, cv2.COLOR_RGB2BGR),
        )
        cv2.imwrite(
            str(args.output / f"data/disparity/{index:06d}.png"),
            np.clip(np.rint(disparity * 128.0), 0, 65535).astype(np.uint16),
        )
        np.save(args.output / f"gt_disparity/disparity_{index:05d}.npy", disparity)
        np.save(args.output / f"gt_depth_mm/depth_{index:05d}.npy", left_depth)

        c2w_cv = left_pose_gl @ opengl_to_opencv
        poses_c2w.append(c2w_cv)
        frame_records.append({"camera-pose": np.linalg.inv(c2w_cv).tolist()})
        print(
            f"{index + 1}/{args.frames} valid={left_valid.mean():.3f} "
            f"disp50={np.median(disparity[left_valid]):.1f}",
            flush=True,
        )

    renderer.delete()
    p1 = np.array(((fx, 0, cx, 0), (0, fy, cy, 0), (0, 0, 1, 0)))
    p2 = p1.copy()
    p2[0, 3] = -fx * baseline_mm
    calibration = {
        "P1": matrix_payload(p1),
        "P2": matrix_payload(p2),
        "R1": matrix_payload(np.eye(3)),
    }
    (args.output / "stereo_calib.json").write_text(json.dumps(calibration, indent=2))
    with tarfile.open(args.output / "raw/data/frame_data.tar.gz", "w:gz") as archive:
        for index, record in enumerate(frame_records):
            payload = json.dumps(record).encode("utf-8")
            info = tarfile.TarInfo(f"frame_data{index:06d}.json")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))

    translation_mm = float(
        np.linalg.norm(poses_c2w[-1][:3, 3] - poses_c2w[0][:3, 3])
    )
    qc = {
        "mean_valid_coverage": float(np.mean(valid_coverages)),
        "final_translation_mm": translation_mm,
        "max_disparity_identity_error_px": float(max(disparity_consistency)),
        "passed": bool(
            np.mean(valid_coverages) >= 0.70
            and translation_mm >= 4.0
            and max(disparity_consistency) <= 1e-5
        ),
    }
    metadata = {
        "source_mesh": str(args.mesh),
        "trajectory": args.trajectory,
        "frames": args.frames,
        "image_size": [width, height],
        "units": "millimetres",
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "baseline_mm": baseline_mm,
        "depth_definition": "left-camera positive optical-z",
        "disparity_definition": "fx * baseline_mm / optical_z",
        "pose_definition": "left-camera world-to-camera in frame_data archive",
        "rigid_scene": True,
        "material_roughness": 0.24,
        "poses_c2w_opencv": [pose.tolist() for pose in poses_c2w],
        "qc": qc,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    if not qc["passed"]:
        raise RuntimeError(f"Preregistered renderer QC failed: {qc}")


if __name__ == "__main__":
    main()
