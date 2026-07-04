#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vsf_lab.discriminability import compute_tensor_discriminability  # noqa: E402
from vsf_lab.experiment_utils import (  # noqa: E402
    add_imu_preintegration_arguments,
    align_frame_pair,
    load_imu_lidar_extrinsic,
    load_matrix,
    make_imu_preintegration_options,
    print_frame_statistics,
)
from vsf_lab.imu_reader import read_imu_samples_from_bag  # noqa: E402
from vsf_lab.pointcloud_utils import filter_points, voxel_downsample_frame  # noqa: E402
from vsf_lab.range_structure import compute_ring4_structure_field, infer_n_scan_from_rings  # noqa: E402
from vsf_lab.repeatability import compute_repeatability, transform_points_vectors_tensors  # noqa: E402
from vsf_lab.rosbag_reader import read_pointcloud_frames_from_bag  # noqa: E402
from vsf_lab.structure_downsample import voxel_downsample_structure_field  # noqa: E402
from vsf_lab.structure_vector import compute_virtual_structure_vectors  # noqa: E402
from vsf_lab.visualize_open3d import visualize_two_frame_repeatability  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Two-frame virtual structure experiment")
    parser.add_argument("--bag", required=True)
    parser.add_argument("--topic", default="/cx/cloud")
    parser.add_argument("--imu_topic", default="/imu_data")
    parser.add_argument("--idx0", type=int, default=0)
    parser.add_argument("--idx1", type=int, default=1)
    parser.add_argument("--min_range", type=float, default=1.0)
    parser.add_argument("--max_range", type=float, default=80.0)
    parser.add_argument("--z_min", type=float)
    parser.add_argument("--z_max", type=float)
    parser.add_argument("--voxel", type=float, default=0.15)
    parser.add_argument(
        "--structure_method",
        choices=("radius", "ring4"),
        default="ring4",
        help="ring4 is the new range-image four-neighborhood method; radius keeps the old baseline.",
    )
    parser.add_argument("--radius", type=float, default=0.8)
    parser.add_argument("--max_neighbors", type=int, default=16)
    parser.add_argument("--min_neighbors", type=int, default=6)
    parser.add_argument("--n_scan", type=int, default=0, help="vertical ring count; 0=auto from max ring+1")
    parser.add_argument("--horizon_scan", type=int, default=1800)
    parser.add_argument("--col_angle_mode", choices=("xy", "yx"), default="xy")
    parser.add_argument("--col_search_span", type=int, default=1)
    parser.add_argument("--ring4_min_confidence", type=float, default=0.05)
    parser.add_argument("--ring4_min_pairs", type=int, default=4)
    parser.add_argument("--no_orient_to_view", action="store_true")
    parser.add_argument(
        "--align", choices=("identity", "icp", "matrix", "imu", "imu_icp"), default="identity"
    )
    parser.add_argument("--matrix", help="4x4 T_10 text file for --align matrix")
    parser.add_argument("--imu_lidar_extrinsic", choices=("identity", "matrix"), default="identity")
    parser.add_argument("--imu_lidar_matrix")
    parser.add_argument(
        "--imu_rotation_source", choices=("orientation", "gyro", "auto"), default="auto"
    )
    parser.add_argument("--imu_use_translation", action="store_true", help="use ESKF-style IMU preintegration translation in the alignment transform")
    add_imu_preintegration_arguments(parser)
    parser.add_argument("--icp_voxel", type=float, default=0.3)
    parser.add_argument("--icp_max_distance", type=float, default=1.0)
    parser.add_argument("--match_radius", type=float, default=0.5)
    parser.add_argument("--compute_discriminability", action="store_true")
    parser.add_argument("--negative_min_radius", type=float, default=2.0)
    parser.add_argument("--negative_samples", type=int, default=20000)
    parser.add_argument("--open3d", action="store_true")
    parser.add_argument("--max_arrows", type=int, default=2000)
    parser.add_argument("--arrow_scale", type=float, default=0.5)
    parser.add_argument("--results_dir", default="results")
    return parser.parse_args()


def _compute_field(raw, args, n_scan: int):
    filtered = filter_points(raw, args.min_range, args.max_range, args.z_min, args.z_max)
    if args.structure_method == "ring4":
        # Critical: compute ring-image structures before voxel downsampling, otherwise
        # the up/right/down/left scan topology is destroyed.
        raw_field = compute_ring4_structure_field(
            filtered.points,
            filtered.ring,
            n_scan=n_scan,
            horizon_scan=args.horizon_scan,
            col_angle_mode=args.col_angle_mode,
            min_confidence=args.ring4_min_confidence,
            min_pairs=args.ring4_min_pairs,
            col_search_span=args.col_search_span,
            orient_to_view=not args.no_orient_to_view,
        )
        field = voxel_downsample_structure_field(raw_field, args.voxel)
        return filtered, field, raw_field

    frame = voxel_downsample_frame(filtered, args.voxel)
    field = compute_virtual_structure_vectors(
        frame.points, args.radius, args.max_neighbors, args.min_neighbors
    )
    return frame, field, field


def main() -> int:
    args = parse_args()
    raw0, raw1 = read_pointcloud_frames_from_bag(args.bag, args.topic, [args.idx0, args.idx1])
    print_frame_statistics(raw0, args.topic, "FRAME0")
    print_frame_statistics(raw1, args.topic, "FRAME1")

    n_scan = args.n_scan if args.n_scan > 0 else max(infer_n_scan_from_rings(raw0.ring), infer_n_scan_from_rings(raw1.ring))
    print(f"[RING] n_scan={n_scan} ({'auto' if args.n_scan <= 0 else 'manual'}), horizon_scan={args.horizon_scan}")
    frame0, field0, field0_raw = _compute_field(raw0, args, n_scan)
    frame1, field1, field1_raw = _compute_field(raw1, args, n_scan)
    print(f"[FRAME0] filtered points={len(frame0.points)}, structure points={len(field0.points)}")
    print(f"[FRAME1] filtered points={len(frame1.points)}, structure points={len(field1.points)}")
    print(
        f"[STRUCTURE] method={args.structure_method}, "
        f"raw_valid0={np.sum(field0_raw.valid)}, raw_valid1={np.sum(field1_raw.valid)}, "
        f"valid0={np.sum(field0.valid)}, valid1={np.sum(field1.valid)}"
    )
    if args.structure_method == "ring4":
        print(
            "[RING4] confidence protects against vector cancellation: "
            "s_i=||sum_k b_k||/(sum_k ||b_k||+eps)."
        )

    imu_samples = None
    extrinsic = None
    if args.align in {"imu", "imu_icp"}:
        print(f"[IMU] lidar t0={frame0.stamp:.9f}")
        print(f"[IMU] lidar t1={frame1.stamp:.9f}")
        imu_samples = read_imu_samples_from_bag(
            args.bag,
            args.imu_topic,
            min(frame0.stamp, frame1.stamp) - 0.1,
            max(frame0.stamp, frame1.stamp) + 0.1,
        )
        extrinsic = load_imu_lidar_extrinsic(args.imu_lidar_extrinsic, args.imu_lidar_matrix)
        if args.imu_use_translation:
            print("[WARN] IMU acceleration translation is enabled for debugging only.")
        else:
            print("[IMU] use rotation prior only; translation prior is set to zero.")

    matrix = load_matrix(args.matrix, "T_10") if args.matrix else None
    print(f"[ALIGN] mode={args.align}")
    alignment = align_frame_pair(
        field0.points,
        field1.points,
        args.align,
        t0=frame0.stamp,
        t1=frame1.stamp,
        imu_samples=imu_samples,
        imu_rotation_source=args.imu_rotation_source,
        T_lidar_imu=extrinsic,
        imu_use_translation=args.imu_use_translation,
        imu_preintegration_options=make_imu_preintegration_options(args) if args.imu_use_translation else None,
        matrix=matrix,
        icp_voxel_size=args.icp_voxel,
        icp_max_correspondence_distance=args.icp_max_distance,
    )
    if args.align in {"imu", "imu_icp"}:
        print(f"[IMU] samples used={alignment.imu_sample_count}")
        print(f"[IMU] rotation source={alignment.imu_rotation_source}")
        print(
            "[IMU] relative yaw/pitch/roll="
            f"{alignment.imu_delta_yaw_deg:.4f}/"
            f"{alignment.imu_delta_pitch_deg:.4f}/"
            f"{alignment.imu_delta_roll_deg:.4f} deg"
        )
        print(f"[IMU] use translation={str(args.imu_use_translation).lower()}")
        print(
            "[IMU] relative translation="
            f"({alignment.imu_delta_tx:.4f}, {alignment.imu_delta_ty:.4f}, {alignment.imu_delta_tz:.4f}) m, "
            f"norm={alignment.imu_delta_translation_norm:.4f} m"
        )
        if alignment.imu_pose_covariance is not None:
            print("[IMU] pose covariance diag=" + np.array2string(np.diag(alignment.imu_pose_covariance), precision=3))
    if args.align in {"icp", "imu_icp"}:
        init_name = "imu" if args.align == "imu_icp" else "identity"
        print(
            f"[ICP] init={init_name}, fitness={alignment.icp_fitness:.6f}, "
            f"rmse={alignment.icp_rmse:.6f}"
        )

    result = compute_repeatability(field0, field1, alignment.transform, args.match_radius)
    print("[REPEATABILITY]")
    for key, value in result.metrics_dict().items():
        if isinstance(value, float):
            print(f"  {key}={value:.6f}")
        else:
            print(f"  {key}={value}")

    discrim_payload = {}
    if args.compute_discriminability:
        discrim = compute_tensor_discriminability(
            field0,
            field1,
            alignment.transform,
            positive_radius=args.match_radius,
            negative_min_radius=args.negative_min_radius,
            sample_count=args.negative_samples,
        )
        discrim_payload = {f"discriminability_{k}": v for k, v in discrim.metrics_dict().items()}
        print("[DISCRIMINABILITY]")
        for key, value in discrim_payload.items():
            if isinstance(value, float):
                print(f"  {key}={value:.6f}")
            else:
                print(f"  {key}={value}")

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    payload = result.metrics_dict()
    payload.update(discrim_payload)
    payload.update(
        {
            "structure_method": args.structure_method,
            "ring4_min_confidence": args.ring4_min_confidence,
            "align_mode": args.align,
            "imu_sample_count": alignment.imu_sample_count,
            "imu_rotation_source": alignment.imu_rotation_source,
            "imu_delta_roll_deg": alignment.imu_delta_roll_deg,
            "imu_delta_pitch_deg": alignment.imu_delta_pitch_deg,
            "imu_delta_yaw_deg": alignment.imu_delta_yaw_deg,
            "imu_delta_tx": alignment.imu_delta_tx,
            "imu_delta_ty": alignment.imu_delta_ty,
            "imu_delta_tz": alignment.imu_delta_tz,
            "imu_delta_translation_norm": alignment.imu_delta_translation_norm,
            "imu_delta_time": alignment.imu_delta_time,
            "imu_use_translation": bool(args.imu_use_translation),
            "imu_pose_covariance": alignment.imu_pose_covariance.tolist() if alignment.imu_pose_covariance is not None else None,
            "icp_fitness": alignment.icp_fitness,
            "icp_rmse": alignment.icp_rmse,
            "T_10": alignment.transform.tolist(),
        }
    )
    (results_dir / "two_frame_metrics.json").write_text(
        json.dumps(payload, indent=2, allow_nan=True), encoding="utf-8"
    )
    match_columns = (
        "point0_index",
        "point1_index",
        "match_distance",
        "score",
        "angle_deg",
        "tensor_distance",
        "tensor_score",
        "confidence0",
        "confidence1",
        "confidence_product",
    )
    with (results_dir / "two_frame_matches.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(match_columns)
        writer.writerows(
            zip(
                result.matches.point0_indices,
                result.matches.point1_indices,
                result.matches.distances,
                result.matches.scores,
                result.matches.angles_deg,
                result.matches.tensor_distances,
                result.matches.tensor_scores,
                result.matches.confidence0,
                result.matches.confidence1,
                result.matches.confidence_product,
            )
        )

    points0_in_1, vectors0_in_1, tensors0_in_1 = transform_points_vectors_tensors(
        field0.points, field0.vectors, field0.tensors, alignment.transform
    )
    np.savez_compressed(
        results_dir / "two_frame_debug.npz",
        frame0_points=field0.points,
        frame1_points=field1.points,
        frame0_points_in_1=points0_in_1,
        field0_vectors=field0.vectors,
        field1_vectors=field1.vectors,
        field0_vectors_in_1=vectors0_in_1,
        field0_tensors=field0.tensors,
        field1_tensors=field1.tensors,
        field0_tensors_in_1=tensors0_in_1,
        field0_confidence=field0.confidence,
        field1_confidence=field1.confidence,
        field0_valid=field0.valid,
        field1_valid=field1.valid,
        field0_ring=field0.ring if field0.ring is not None else np.empty(0, dtype=np.int32),
        field1_ring=field1.ring if field1.ring is not None else np.empty(0, dtype=np.int32),
        field0_col=field0.col if field0.col is not None else np.empty(0, dtype=np.int32),
        field1_col=field1.col if field1.col is not None else np.empty(0, dtype=np.int32),
        T_10=alignment.transform,
    )

    if args.open3d:
        visualize_two_frame_repeatability(
            points0_in_1,
            field1.points,
            vectors0_in_1,
            field1.vectors,
            result.matches,
            args.max_arrows,
            args.arrow_scale,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
