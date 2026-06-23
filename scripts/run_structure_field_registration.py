#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vsf_lab.continuous_structure_field import ContinuousStructureTensorField  # noqa: E402
from vsf_lab.experiment_utils import (  # noqa: E402
    align_frame_pair,
    load_imu_lidar_extrinsic,
    load_matrix,
    print_frame_statistics,
)
from vsf_lab.imu_reader import read_imu_samples_from_bag  # noqa: E402
from vsf_lab.pointcloud_utils import filter_points  # noqa: E402
from vsf_lab.range_structure import compute_ring4_structure_field, infer_n_scan_from_rings  # noqa: E402
from vsf_lab.rosbag_reader import read_pointcloud_frames_from_bag  # noqa: E402
from vsf_lab.structure_downsample import voxel_downsample_structure_field  # noqa: E402
from vsf_lab.structure_field_registration import register_structure_field  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pure continuous virtual structure tensor field registration"
    )
    parser.add_argument("--bag", required=True)
    parser.add_argument("--topic", default="/cx/cloud")
    parser.add_argument("--idx0", type=int, default=0, help="source frame index")
    parser.add_argument("--idx1", type=int, default=1, help="target/map frame index")
    parser.add_argument("--min_range", type=float, default=1.0)
    parser.add_argument("--max_range", type=float, default=80.0)
    parser.add_argument("--z_min", type=float)
    parser.add_argument("--z_max", type=float)
    parser.add_argument("--voxel", type=float, default=0.15)
    parser.add_argument("--n_scan", type=int, default=0, help="vertical ring count; 0=auto from max ring+1")
    parser.add_argument("--horizon_scan", type=int, default=1800)
    parser.add_argument("--col_angle_mode", choices=("xy", "yx"), default="xy")
    parser.add_argument("--col_search_span", type=int, default=1)
    parser.add_argument("--ring4_min_confidence", type=float, default=0.05)
    parser.add_argument("--ring4_min_pairs", type=int, default=4)
    parser.add_argument("--no_orient_to_view", action="store_true")
    parser.add_argument("--field_radius", type=float, default=0.8)
    parser.add_argument("--field_sigma", type=float, default=0.35)
    parser.add_argument("--lambda_support", type=float, default=0.05)
    parser.add_argument("--max_residual_points", type=int, default=5000)
    parser.add_argument("--min_source_confidence", type=float, default=0.05)
    parser.add_argument("--loss", default="huber")
    parser.add_argument("--f_scale", type=float, default=0.1)
    parser.add_argument("--max_nfev", type=int, default=50)
    parser.add_argument("--verbose", type=int, default=1)
    parser.add_argument(
        "--initial_mode",
        choices=("identity", "matrix", "imu"),
        default="imu",
        help="initial transform source for optimization; IMU is used only as initial guess, not as residual",
    )
    parser.add_argument("--initial_matrix", help="4x4 initial transform T_10; required when --initial_mode matrix")
    parser.add_argument("--imu_topic", default="/imu_data")
    parser.add_argument("--imu_lidar_extrinsic", choices=("identity", "matrix"), default="identity")
    parser.add_argument("--imu_lidar_matrix", help="4x4 T_lidar_imu matrix if IMU and lidar frames differ")
    parser.add_argument(
        "--imu_rotation_source", choices=("orientation", "gyro", "auto"), default="auto"
    )
    parser.add_argument("--imu_use_translation", action="store_true", help="debug only: double integrate acceleration for initial translation")
    parser.add_argument("--imu_time_margin", type=float, default=0.1)
    parser.add_argument("--eval_matrix", help="optional 4x4 reference transform T_10 for evaluation only")
    parser.add_argument("--icp_eval", action="store_true", help="compute ICP transform only for evaluation comparison")
    parser.add_argument("--icp_voxel", type=float, default=0.3)
    parser.add_argument("--icp_max_distance", type=float, default=1.0)
    parser.add_argument("--results_dir", default="results_structure_registration")
    return parser.parse_args()


def _compute_ring4_field(raw, args, n_scan: int):
    filtered = filter_points(raw, args.min_range, args.max_range, args.z_min, args.z_max)
    raw_field = compute_ring4_structure_field(
        filtered.points,
        filtered.ring,
        n_scan=n_scan,
        horizon_scan=args.horizon_scan,
        col_angle_mode=args.col_angle_mode,
        col_search_span=args.col_search_span,
        min_confidence=args.ring4_min_confidence,
        min_pairs=args.ring4_min_pairs,
        orient_to_view=not args.no_orient_to_view,
    )
    ds_field = voxel_downsample_structure_field(raw_field, args.voxel)
    return filtered, raw_field, ds_field


def _pose_error(T_est: np.ndarray, T_ref: np.ndarray) -> tuple[float, float]:
    delta = np.linalg.inv(T_ref) @ T_est
    t_err = float(np.linalg.norm(delta[:3, 3]))
    trace_arg = (float(np.trace(delta[:3, :3])) - 1.0) / 2.0
    trace_arg = float(np.clip(trace_arg, -1.0, 1.0))
    r_err_deg = float(np.degrees(np.arccos(trace_arg)))
    return t_err, r_err_deg



def _make_initial_transform(args, frame0, frame1, field0, field1) -> np.ndarray:
    """Build T_10 initial guess. IMU/matrix is only an optimizer initial value."""
    if args.initial_mode == "identity":
        print("[INIT] mode=identity; T_init=I. Use only for nearly static adjacent frames.")
        return np.eye(4, dtype=np.float64)

    if args.initial_mode == "matrix":
        if not args.initial_matrix:
            raise ValueError("--initial_mode matrix requires --initial_matrix")
        T = load_matrix(args.initial_matrix, "initial T_10")
        print("[INIT] mode=matrix; matrix is used only as initial guess.")
        return T

    if args.initial_mode == "imu":
        print("[INIT] mode=imu; IMU is used only as initial guess, not as optimization residual.")
        print(f"[IMU] lidar t0={frame0.stamp:.9f}")
        print(f"[IMU] lidar t1={frame1.stamp:.9f}")
        t_min = min(frame0.stamp, frame1.stamp) - args.imu_time_margin
        t_max = max(frame0.stamp, frame1.stamp) + args.imu_time_margin
        imu_samples = read_imu_samples_from_bag(args.bag, args.imu_topic, t_min, t_max)
        extrinsic = load_imu_lidar_extrinsic(args.imu_lidar_extrinsic, args.imu_lidar_matrix)
        if args.imu_use_translation:
            print("[WARN] IMU acceleration translation is enabled for initial guess only; it may drift.")
        else:
            print("[IMU] rotation-only initial guess; translation initial value is zero.")
        alignment = align_frame_pair(
            field0.points,
            field1.points,
            "imu",
            t0=frame0.stamp,
            t1=frame1.stamp,
            imu_samples=imu_samples,
            imu_rotation_source=args.imu_rotation_source,
            T_lidar_imu=extrinsic,
            imu_use_translation=args.imu_use_translation,
        )
        print(f"[IMU] samples used={alignment.imu_sample_count}")
        print(f"[IMU] rotation source={alignment.imu_rotation_source}")
        print(
            "[IMU] initial relative rpy="
            f"({alignment.imu_delta_roll_deg:.4f}, "
            f"{alignment.imu_delta_pitch_deg:.4f}, "
            f"{alignment.imu_delta_yaw_deg:.4f}) deg"
        )
        return alignment.transform

    raise ValueError(f"Unsupported initial_mode: {args.initial_mode}")

def main() -> int:
    args = parse_args()
    raw0, raw1 = read_pointcloud_frames_from_bag(args.bag, args.topic, [args.idx0, args.idx1])
    print_frame_statistics(raw0, args.topic, "SOURCE")
    print_frame_statistics(raw1, args.topic, "TARGET")

    n_scan = args.n_scan if args.n_scan > 0 else max(infer_n_scan_from_rings(raw0.ring), infer_n_scan_from_rings(raw1.ring))
    print(f"[RING] n_scan={n_scan} ({'auto' if args.n_scan <= 0 else 'manual'}), horizon_scan={args.horizon_scan}")
    _, raw_field0, field0 = _compute_ring4_field(raw0, args, n_scan)
    _, raw_field1, field1 = _compute_ring4_field(raw1, args, n_scan)
    print(
        f"[RING4] raw_valid source/target={np.sum(raw_field0.valid)}/{np.sum(raw_field1.valid)}, "
        f"downsampled source/target={len(field0.points)}/{len(field1.points)}"
    )
    print("[RING4] confidence s_i=||sum_k b_k||/(sum_k ||b_k||+eps) is enabled.")

    map_field = ContinuousStructureTensorField.from_structure_field(
        field1, radius=args.field_radius, sigma=args.field_sigma
    )
    initial = _make_initial_transform(args, raw0, raw1, field0, field1)
    print("[REGISTER] pure structure tensor field residual only; no ICP/point-to-plane residual is used.")
    result = register_structure_field(
        field0,
        map_field,
        initial_transform=initial,
        lambda_support=args.lambda_support,
        max_points=args.max_residual_points,
        min_source_confidence=args.min_source_confidence,
        loss=args.loss,
        f_scale=args.f_scale,
        max_nfev=args.max_nfev,
        verbose=args.verbose,
    )
    euler = Rotation.from_matrix(result.transform[:3, :3]).as_euler("xyz", degrees=True)
    print(f"[RESULT] success={result.success}, nfev={result.nfev}, cost={result.cost:.6f}")
    print(
        "[RESULT] T_10 translation="
        f"({result.transform[0,3]:.4f}, {result.transform[1,3]:.4f}, {result.transform[2,3]:.4f}), "
        f"rpy=({euler[0]:.3f}, {euler[1]:.3f}, {euler[2]:.3f}) deg"
    )

    payload = {
        "success": result.success,
        "message": result.message,
        "nfev": result.nfev,
        "cost": result.cost,
        "residual_count": result.residual_count,
        "T_10_est": result.transform.tolist(),
        "T_10_initial": initial.tolist(),
        "initial_mode": args.initial_mode,
        "imu_topic": args.imu_topic,
        "imu_rotation_source": args.imu_rotation_source,
        "imu_use_translation": bool(args.imu_use_translation),
        "xi_est": result.xi.tolist(),
        "source_points": int(len(field0.points)),
        "target_points": int(len(field1.points)),
        "source_valid_raw": int(np.sum(raw_field0.valid)),
        "target_valid_raw": int(np.sum(raw_field1.valid)),
        "ring4_min_confidence": args.ring4_min_confidence,
        "field_radius": args.field_radius,
        "field_sigma": args.field_sigma,
        "lambda_support": args.lambda_support,
    }

    if args.eval_matrix:
        T_ref = load_matrix(args.eval_matrix, "reference T_10")
        t_err, r_err = _pose_error(result.transform, T_ref)
        payload["eval_translation_error"] = t_err
        payload["eval_rotation_error_deg"] = r_err
        print(f"[EVAL] matrix translation_error={t_err:.6f}, rotation_error={r_err:.6f} deg")

    if args.icp_eval:
        icp_diag = align_frame_pair(
            field0.points,
            field1.points,
            "icp",
            t0=raw0.stamp,
            t1=raw1.stamp,
            icp_voxel_size=args.icp_voxel,
            icp_max_correspondence_distance=args.icp_max_distance,
        )
        payload["T_10_icp_eval"] = icp_diag.transform.tolist()
        payload["icp_eval_fitness"] = icp_diag.icp_fitness
        payload["icp_eval_rmse"] = icp_diag.icp_rmse
        t_err_icp, r_err_icp = _pose_error(result.transform, icp_diag.transform)
        payload["relative_to_icp_translation_error"] = t_err_icp
        payload["relative_to_icp_rotation_error_deg"] = r_err_icp
        print(
            f"[ICP EVAL ONLY] fitness={icp_diag.icp_fitness:.6f}, rmse={icp_diag.icp_rmse:.6f}, "
            f"est_vs_icp trans={t_err_icp:.6f}, rot={r_err_icp:.6f} deg"
        )

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "structure_registration_metrics.json").write_text(
        json.dumps(payload, indent=2, allow_nan=True), encoding="utf-8"
    )
    np.savetxt(results_dir / "T_10_structure_field.txt", result.transform)
    np.savez_compressed(
        results_dir / "structure_registration_debug.npz",
        source_points=field0.points,
        source_tensors=field0.tensors,
        source_vectors=field0.vectors,
        source_confidence=field0.confidence,
        target_points=field1.points,
        target_tensors=field1.tensors,
        target_vectors=field1.vectors,
        target_confidence=field1.confidence,
        T_10_est=result.transform,
        T_10_initial=initial,
    )
    print(f"[RESULTS] saved to {results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
