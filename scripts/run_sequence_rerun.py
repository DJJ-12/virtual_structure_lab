#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vsf_lab.experiment_utils import (  # noqa: E402
    align_frame_pair,
    load_imu_lidar_extrinsic,
    load_matrix,
    print_frame_statistics,
)
from vsf_lab.imu_reader import read_imu_samples_from_bag  # noqa: E402
from vsf_lab.pointcloud_utils import filter_points, voxel_downsample_frame  # noqa: E402
from vsf_lab.repeatability import compute_repeatability  # noqa: E402
from vsf_lab.rosbag_reader import read_pointcloud_frames_from_bag  # noqa: E402
from vsf_lab.structure_vector import compute_virtual_structure_vectors  # noqa: E402
from vsf_lab.visualize_rerun import log_sequence_to_rerun  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sequence virtual structure experiment")
    parser.add_argument("--bag", required=True)
    parser.add_argument("--topic", default="/cx/cloud")
    parser.add_argument("--imu_topic", default="/imu_data")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--min_range", type=float, default=1.0)
    parser.add_argument("--max_range", type=float, default=80.0)
    parser.add_argument("--z_min", type=float)
    parser.add_argument("--z_max", type=float)
    parser.add_argument("--voxel", type=float, default=0.15)
    parser.add_argument("--radius", type=float, default=0.8)
    parser.add_argument("--max_neighbors", type=int, default=16)
    parser.add_argument("--min_neighbors", type=int, default=6)
    parser.add_argument(
        "--align", choices=("identity", "icp", "matrix", "imu", "imu_icp"), default="identity"
    )
    parser.add_argument("--matrix")
    parser.add_argument("--imu_lidar_extrinsic", choices=("identity", "matrix"), default="identity")
    parser.add_argument("--imu_lidar_matrix")
    parser.add_argument(
        "--imu_rotation_source", choices=("orientation", "gyro", "auto"), default="auto"
    )
    parser.add_argument("--imu_use_translation", action="store_true")
    parser.add_argument("--icp_voxel", type=float, default=0.3)
    parser.add_argument("--icp_max_distance", type=float, default=1.0)
    parser.add_argument("--match_radius", type=float, default=0.5)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--results_dir", default="results")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.count < 2:
        raise ValueError("--count must be at least 2")
    indices = list(range(args.start, args.start + args.count))
    raw_frames = read_pointcloud_frames_from_bag(args.bag, args.topic, indices)
    frames = []
    fields = []
    for index, raw in zip(indices, raw_frames):
        print_frame_statistics(raw, args.topic, f"FRAME{index}")
        frame = voxel_downsample_frame(
            filter_points(raw, args.min_range, args.max_range, args.z_min, args.z_max),
            args.voxel,
        )
        field = compute_virtual_structure_vectors(
            frame.points, args.radius, args.max_neighbors, args.min_neighbors
        )
        print(
            f"[STRUCTURE] frame={index}, points={len(frame.points)}, "
            f"valid={np.sum(field.valid)}"
        )
        frames.append(frame)
        fields.append(field)

    imu_samples = None
    extrinsic = None
    if args.align in {"imu", "imu_icp"}:
        imu_samples = read_imu_samples_from_bag(
            args.bag,
            args.imu_topic,
            min(frame.stamp for frame in frames) - 0.1,
            max(frame.stamp for frame in frames) + 0.1,
        )
        extrinsic = load_imu_lidar_extrinsic(
            args.imu_lidar_extrinsic, args.imu_lidar_matrix
        )
        if args.imu_use_translation:
            print("[WARN] IMU acceleration translation is enabled for debugging only.")
        else:
            print("[IMU] use rotation prior only; translation prior is set to zero.")
    matrix = load_matrix(args.matrix, "T_10") if args.matrix else None

    rows: list[dict] = []
    rerun_frames: list[dict] = []
    for pair_index in range(len(frames) - 1):
        frame0, frame1 = frames[pair_index : pair_index + 2]
        field0, field1 = fields[pair_index : pair_index + 2]
        alignment = align_frame_pair(
            frame0.points,
            frame1.points,
            args.align,
            t0=frame0.stamp,
            t1=frame1.stamp,
            imu_samples=imu_samples,
            imu_rotation_source=args.imu_rotation_source,
            T_lidar_imu=extrinsic,
            imu_use_translation=args.imu_use_translation,
            matrix=matrix,
            icp_voxel_size=args.icp_voxel,
            icp_max_correspondence_distance=args.icp_max_distance,
        )
        result = compute_repeatability(
            field0, field1, alignment.transform, args.match_radius
        )
        row = {
            "frame0_index": indices[pair_index],
            "frame1_index": indices[pair_index + 1],
            "stamp0": frame0.stamp,
            "stamp1": frame1.stamp,
            "align_mode": args.align,
            "imu_sample_count": alignment.imu_sample_count,
            "imu_rotation_source": alignment.imu_rotation_source,
            "imu_delta_roll_deg": alignment.imu_delta_roll_deg,
            "imu_delta_pitch_deg": alignment.imu_delta_pitch_deg,
            "imu_delta_yaw_deg": alignment.imu_delta_yaw_deg,
            "icp_fitness": alignment.icp_fitness,
            "icp_rmse": alignment.icp_rmse,
            **result.metrics_dict(),
        }
        rows.append(row)
        print(
            f"[PAIR {indices[pair_index]}->{indices[pair_index + 1]}] "
            f"align={args.align}, matches={result.matched_count}, "
            f"ratio={result.matched_ratio:.4f}, median_score={result.median_score:.4f}, "
            f"median_angle={result.median_angle_deg:.3f} deg"
        )
        scores = np.full(len(field0.points), np.nan)
        scores[result.matches.point0_indices] = result.matches.scores
        rerun_frames.append(
            {
                "frame_index": indices[pair_index],
                "points": field0.points,
                "vectors": field0.vectors,
                "valid": field0.valid,
                "scores": scores,
            }
        )
    rerun_frames.append(
        {
            "frame_index": indices[-1],
            "points": fields[-1].points,
            "vectors": fields[-1].vectors,
            "valid": fields[-1].valid,
        }
    )

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    output = results_dir / "sequence_metrics.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[RESULTS] saved {output}")

    if args.rerun:
        log_sequence_to_rerun(rerun_frames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

