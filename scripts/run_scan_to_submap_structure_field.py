#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vsf_lab.experiment_utils import (  # noqa: E402
    add_imu_preintegration_arguments,
    align_frame_pair,
    load_imu_lidar_extrinsic,
    make_imu_preintegration_options,
)
from vsf_lab.imu_reader import read_imu_samples_from_bag  # noqa: E402
from vsf_lab.observability import analyze_hessian  # noqa: E402
from vsf_lab.pointcloud_utils import filter_points  # noqa: E402
from vsf_lab.range_structure import compute_ring4_structure_field  # noqa: E402
from vsf_lab.rosbag_reader import read_pointcloud_frames_from_bag  # noqa: E402
from vsf_lab.structure_downsample import voxel_downsample_structure_field  # noqa: E402
from vsf_lab.structure_field_registration import register_structure_field  # noqa: E402
from vsf_lab.submap import (  # noqa: E402
    StructureKeyframe,
    StructureSubmap,
    transform_structure_field,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pure virtual-structure scan-to-submap odometry")
    parser.add_argument("--bag", required=True)
    parser.add_argument("--topic", default="/cx/cloud")
    parser.add_argument("--imu_topic", default="/imu_data")
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, required=True)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--min_range", type=float, default=1.0)
    parser.add_argument("--max_range", type=float, default=80.0)
    parser.add_argument("--z_min", type=float)
    parser.add_argument("--z_max", type=float)
    parser.add_argument("--n_scan", type=int, default=0)
    parser.add_argument("--horizon_scan", type=int, default=1800)
    parser.add_argument("--col_angle_mode", choices=("xy", "yx"), default="xy")
    parser.add_argument("--col_search_span", type=int, default=1)
    parser.add_argument("--ring4_min_confidence", type=float, default=0.05)
    parser.add_argument("--voxel", type=float, default=0.15)
    parser.add_argument("--submap_keyframes", type=int, default=10)
    parser.add_argument("--keyframe_stride", type=int, default=1)
    parser.add_argument("--field_radius", type=float, default=0.8)
    parser.add_argument("--field_sigma", type=float, default=0.35)
    parser.add_argument("--max_residual_points", type=int, default=8000)
    parser.add_argument("--min_source_confidence", type=float, default=0.05)
    parser.add_argument("--initial_mode", choices=("imu", "constant_velocity", "identity"), default="imu")
    parser.add_argument("--imu_rotation_source", choices=("auto", "orientation", "gyro"), default="auto")
    parser.add_argument("--imu_use_translation", action="store_true")
    parser.add_argument("--imu_gravity_mode", choices=("fixed", "auto_mean"), default="fixed")
    parser.add_argument("--imu_zero_z_translation", action="store_true")
    parser.add_argument("--imu_lidar_extrinsic", choices=("identity", "matrix"), default="identity")
    parser.add_argument("--imu_lidar_matrix")
    add_imu_preintegration_arguments(parser)
    parser.add_argument("--max_nfev", type=int, default=30)
    parser.add_argument("--loss", default="linear")
    parser.add_argument("--f_scale", type=float, default=0.1)
    parser.add_argument("--hessian_eps", type=float, default=1e-8)
    parser.add_argument("--results_dir", default="results_scan_to_submap")
    return parser.parse_args()


def _scan_field(raw, args):
    filtered = filter_points(raw, args.min_range, args.max_range, args.z_min, args.z_max)
    n_scan = args.n_scan if args.n_scan > 0 else int(np.max(filtered.ring)) + 1
    ring_field = compute_ring4_structure_field(
        filtered.points,
        filtered.ring,
        n_scan=n_scan,
        horizon_scan=args.horizon_scan,
        col_angle_mode=args.col_angle_mode,
        col_search_span=args.col_search_span,
        min_confidence=args.ring4_min_confidence,
    )
    return voxel_downsample_structure_field(ring_field, args.voxel), int(np.sum(ring_field.valid))


def _imu_options(args, samples):
    options = make_imu_preintegration_options(args)
    if args.imu_gravity_mode == "auto_mean" and samples:
        gravity = float(np.mean([np.linalg.norm(sample.linear_acceleration) for sample in samples]))
        options = replace(options, gravity=gravity)
    return options


def _predict_pose(args, frames, frame_position, poses, imu_samples, extrinsic, imu_options):
    previous_pose = poses[-1]
    if args.initial_mode == "identity":
        return previous_pose.copy(), "identity_motion"
    if args.initial_mode == "constant_velocity":
        if len(poses) < 2:
            return previous_pose.copy(), "constant_velocity_unavailable"
        return poses[-1] @ np.linalg.inv(poses[-2]) @ poses[-1], "constant_velocity"
    previous, current = frames[frame_position - 1], frames[frame_position]
    try:
        diag = align_frame_pair(
            previous.points,
            current.points,
            "imu",
            t0=previous.stamp,
            t1=current.stamp,
            imu_samples=imu_samples,
            imu_rotation_source=args.imu_rotation_source,
            T_lidar_imu=extrinsic,
            imu_use_translation=args.imu_use_translation,
            imu_preintegration_options=imu_options,
        )
        T_current_previous = diag.transform.copy()
        if args.imu_zero_z_translation:
            T_current_previous[2, 3] = 0.0
        return previous_pose @ np.linalg.inv(T_current_previous), "imu"
    except Exception as exc:
        print(f"[WARN] IMU prediction failed; using previous pose: {exc}")
        return previous_pose.copy(), "imu_fallback"


def _trajectory_tum_line(stamp: float, T: np.ndarray) -> str:
    quaternion = Rotation.from_matrix(T[:3, :3]).as_quat()
    values = [stamp, *T[:3, 3], *quaternion]
    return " ".join(f"{float(value):.12g}" for value in values)


def main() -> int:
    args = parse_args()
    if args.end_idx < args.start_idx or args.stride <= 0 or args.keyframe_stride <= 0:
        raise ValueError("invalid frame range or stride")
    frame_indices = list(range(args.start_idx, args.end_idx + 1, args.stride))
    frames = read_pointcloud_frames_from_bag(args.bag, args.topic, frame_indices)
    imu_samples = None
    extrinsic = np.eye(4)
    imu_options = None
    if args.initial_mode == "imu":
        imu_samples = read_imu_samples_from_bag(
            args.bag, args.imu_topic, frames[0].stamp - 0.1, frames[-1].stamp + 0.1
        )
        extrinsic = load_imu_lidar_extrinsic(args.imu_lidar_extrinsic, args.imu_lidar_matrix)
        imu_options = _imu_options(args, imu_samples)

    output = Path(args.results_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "frame_metrics.jsonl"
    submap = StructureSubmap(args.submap_keyframes, args.voxel)
    poses: list[np.ndarray] = []
    tum_lines: list[str] = []
    matrix_lines: list[str] = []

    for position, (frame_idx, raw) in enumerate(zip(frame_indices, frames)):
        scan_field, raw_valid = _scan_field(raw, args)
        if position == 0:
            pose = np.eye(4)
            poses.append(pose)
            field_map = transform_structure_field(scan_field, pose)
            submap.add_keyframe(StructureKeyframe(frame_idx, raw.stamp, pose, scan_field, field_map))
            metric = {
                "frame_idx": frame_idx,
                "stamp": raw.stamp,
                "source_points": int(len(scan_field.points)),
                "valid_residual_points": 0,
                "invalid_query_ratio": 0.0,
                "initial_cost": 0.0,
                "final_cost": 0.0,
                "cost_reduction_ratio": 0.0,
                "nfev": 0,
                "success": True,
                "prediction_mode": "origin",
                "translation": pose[:3, 3].tolist(),
                "rpy_deg": [0.0, 0.0, 0.0],
                "hessian_eigenvalues": [0.0] * 6,
                "hessian_condition_number": 0.0,
                "hessian_numerical_rank": 0,
                "hessian_degenerate": True,
                "translation_block_eigenvalues": [0.0] * 3,
                "rotation_block_eigenvalues": [0.0] * 3,
            }
        else:
            initial, prediction_mode = _predict_pose(
                args, frames, position, poses, imu_samples, extrinsic, imu_options
            )
            map_field = submap.build_continuous_field(args.field_radius, args.field_sigma)
            result = register_structure_field(
                scan_field,
                map_field,
                initial,
                args.max_residual_points,
                args.min_source_confidence,
                args.loss,
                args.f_scale,
                args.max_nfev,
            )
            pose = result.transform
            poses.append(pose)
            hessian = analyze_hessian(result.jacobian, args.hessian_eps)
            reduction = (result.initial_cost - result.cost) / max(result.initial_cost, 1e-12)
            metric = {
                "frame_idx": frame_idx,
                "stamp": raw.stamp,
                "source_points": int(len(scan_field.points)),
                "raw_valid_structure_points": raw_valid,
                "valid_residual_points": result.stats["valid_residual_points"],
                "invalid_query_ratio": result.stats["invalid_query_ratio"],
                "initial_cost": result.initial_cost,
                "final_cost": result.cost,
                "cost_reduction_ratio": reduction,
                "nfev": result.nfev,
                "success": result.success,
                "prediction_mode": prediction_mode,
                "translation": pose[:3, 3].tolist(),
                "rpy_deg": Rotation.from_matrix(pose[:3, :3]).as_euler("xyz", degrees=True).tolist(),
                "hessian_eigenvalues": hessian["eigenvalues"],
                "hessian_condition_number": hessian["condition_number"],
                "hessian_numerical_rank": hessian["numerical_rank"],
                "hessian_degenerate": hessian["degenerate"],
                "translation_block_eigenvalues": hessian["translation_block_eigenvalues"],
                "rotation_block_eigenvalues": hessian["rotation_block_eigenvalues"],
            }
            if position % args.keyframe_stride == 0:
                field_map = transform_structure_field(scan_field, pose)
                submap.add_keyframe(
                    StructureKeyframe(frame_idx, raw.stamp, pose, scan_field, field_map)
                )
            print(
                f"[FRAME {frame_idx}] cost={result.initial_cost:.5g}->{result.cost:.5g}, "
                f"rank={hessian['numerical_rank']}/6, invalid={result.stats['invalid_query_ratio']:.3f}"
            )

        with metrics_path.open("a" if position else "w", encoding="utf-8") as handle:
            handle.write(json.dumps(metric, allow_nan=True) + "\n")
        tum_lines.append(_trajectory_tum_line(raw.stamp, pose))
        matrix_lines.append(
            " ".join([str(frame_idx), f"{raw.stamp:.12g}"] + [f"{value:.12g}" for value in pose.reshape(-1)])
        )

    (output / "trajectory_tum.txt").write_text("\n".join(tum_lines) + "\n", encoding="utf-8")
    (output / "trajectory_matrix.txt").write_text("\n".join(matrix_lines) + "\n", encoding="utf-8")
    merged = submap.merged_structure_field()
    np.savez_compressed(
        output / "submap_debug.npz",
        points=merged.points,
        tensors=merged.tensors,
        vectors=merged.vectors,
        confidence=merged.confidence,
        poses=np.asarray(poses),
        frame_indices=np.asarray(frame_indices),
    )
    print(f"[RESULTS] trajectory and per-frame Hessian metrics saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

