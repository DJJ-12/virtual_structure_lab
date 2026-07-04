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

from vsf_lab.continuous_structure_field import ContinuousStructureTensorField  # noqa: E402
from vsf_lab.experiment_utils import (  # noqa: E402
    add_imu_preintegration_arguments,
    align_frame_pair,
    load_imu_lidar_extrinsic,
    load_matrix,
    make_imu_preintegration_options,
    print_frame_statistics,
)
from vsf_lab.imu_reader import read_imu_samples_from_bag  # noqa: E402
from vsf_lab.observability import analyze_hessian  # noqa: E402
from vsf_lab.pointcloud_utils import filter_points  # noqa: E402
from vsf_lab.range_structure import compute_ring4_structure_field  # noqa: E402
from vsf_lab.rosbag_reader import read_pointcloud_frames_from_bag  # noqa: E402
from vsf_lab.structure_downsample import voxel_downsample_structure_field  # noqa: E402
from vsf_lab.structure_field_registration import register_structure_field  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analytic-Jacobian pure structure-field registration")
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
    parser.add_argument("--n_scan", type=int, default=0, help="0 infers max(ring)+1")
    parser.add_argument("--horizon_scan", type=int, default=1800)
    parser.add_argument("--col_angle_mode", choices=("xy", "yx"), default="xy")
    parser.add_argument("--col_search_span", type=int, default=1)
    parser.add_argument("--ring4_min_confidence", type=float, default=0.05)
    parser.add_argument("--ring4_min_pairs", type=int, default=4)
    parser.add_argument("--no_orient_to_view", action="store_true")
    parser.add_argument("--field_radius", type=float, default=0.8)
    parser.add_argument("--field_sigma", type=float, default=0.35)
    parser.add_argument("--max_residual_points", type=int, default=8000)
    parser.add_argument("--min_source_confidence", type=float, default=0.05)
    parser.add_argument("--initial_mode", choices=("identity", "matrix", "imu"), default="identity")
    parser.add_argument("--initial_matrix")
    parser.add_argument("--imu_rotation_source", choices=("auto", "orientation", "gyro"), default="auto")
    parser.add_argument("--imu_use_translation", action="store_true")
    parser.add_argument("--imu_gravity_mode", choices=("fixed", "auto_mean"), default="fixed")
    parser.add_argument("--imu_zero_z_translation", action="store_true")
    parser.add_argument("--imu_lidar_extrinsic", choices=("identity", "matrix"), default="identity")
    parser.add_argument("--imu_lidar_matrix")
    add_imu_preintegration_arguments(parser)
    parser.add_argument("--loss", default="linear")
    parser.add_argument("--f_scale", type=float, default=0.1)
    parser.add_argument("--max_nfev", type=int, default=50)
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument("--hessian_eps", type=float, default=1e-8)
    parser.add_argument("--eval_matrix")
    parser.add_argument("--icp_eval", action="store_true", help="ICP comparison only; never enters optimization")
    parser.add_argument("--icp_voxel", type=float, default=0.3)
    parser.add_argument("--icp_max_distance", type=float, default=1.0)
    parser.add_argument("--results_dir", default="results_cx_structure_registration")
    return parser.parse_args()


def _compute_ring4_field(raw, args):
    filtered = filter_points(raw, args.min_range, args.max_range, args.z_min, args.z_max)
    n_scan = args.n_scan if args.n_scan > 0 else int(np.max(filtered.ring)) + 1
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
    return raw_field, voxel_downsample_structure_field(raw_field, args.voxel)


def _initial_transform(args, raw0, raw1):
    if args.initial_mode == "identity":
        return np.eye(4), None
    if args.initial_mode == "matrix":
        if not args.initial_matrix:
            raise ValueError("--initial_mode matrix requires --initial_matrix")
        return load_matrix(args.initial_matrix, "initial T_10"), None
    samples = read_imu_samples_from_bag(
        args.bag, args.imu_topic, raw0.stamp - 0.1, raw1.stamp + 0.1
    )
    extrinsic = load_imu_lidar_extrinsic(args.imu_lidar_extrinsic, args.imu_lidar_matrix)
    options = make_imu_preintegration_options(args)
    if args.imu_gravity_mode == "auto_mean" and samples:
        gravity = float(np.mean([np.linalg.norm(s.linear_acceleration) for s in samples]))
        options = replace(options, gravity=gravity)
    diag = align_frame_pair(
        raw0.points,
        raw1.points,
        "imu",
        t0=raw0.stamp,
        t1=raw1.stamp,
        imu_samples=samples,
        imu_rotation_source=args.imu_rotation_source,
        T_lidar_imu=extrinsic,
        imu_use_translation=args.imu_use_translation,
        imu_preintegration_options=options,
    )
    initial = diag.transform.copy()
    if args.imu_zero_z_translation:
        initial[2, 3] = 0.0
    return initial, diag


def _pose_error(T_est: np.ndarray, T_ref: np.ndarray) -> tuple[float, float]:
    delta = np.linalg.inv(T_ref) @ T_est
    return (
        float(np.linalg.norm(delta[:3, 3])),
        float(np.degrees(np.linalg.norm(Rotation.from_matrix(delta[:3, :3]).as_rotvec()))),
    )


def main() -> int:
    args = parse_args()
    raw0, raw1 = read_pointcloud_frames_from_bag(args.bag, args.topic, [args.idx0, args.idx1])
    print_frame_statistics(raw0, args.topic, "SOURCE")
    print_frame_statistics(raw1, args.topic, "TARGET")
    raw_field0, field0 = _compute_ring4_field(raw0, args)
    raw_field1, field1 = _compute_ring4_field(raw1, args)
    map_field = ContinuousStructureTensorField.from_structure_field(
        field1, args.field_radius, args.field_sigma
    )
    initial, imu_diag = _initial_transform(args, raw0, raw1)
    print("[REGISTER] analytic Jacobian enabled")
    print("[REGISTER] objective contains virtual structure tensors only")
    result = register_structure_field(
        field0,
        map_field,
        initial,
        args.max_residual_points,
        args.min_source_confidence,
        args.loss,
        args.f_scale,
        args.max_nfev,
        args.verbose,
    )
    hessian = analyze_hessian(result.jacobian, args.hessian_eps)
    print(f"[HESSIAN] eigenvalues={np.array2string(np.asarray(hessian['eigenvalues']), precision=6)}")
    print(f"[HESSIAN] rank={hessian['numerical_rank']}")
    print(f"[HESSIAN] condition={hessian['condition_number']:.6g}")
    print(f"[HESSIAN] degenerate={hessian['degenerate']}")
    print(f"[HESSIAN] translation eigenvalues={hessian['translation_block_eigenvalues']}")
    print(f"[HESSIAN] rotation eigenvalues={hessian['rotation_block_eigenvalues']}")
    euler = Rotation.from_matrix(result.transform[:3, :3]).as_euler("xyz", degrees=True)
    reduction = (result.initial_cost - result.cost) / max(result.initial_cost, 1e-12)
    payload = {
        "success": result.success,
        "message": result.message,
        "nfev": result.nfev,
        "initial_cost": result.initial_cost,
        "final_cost": result.cost,
        "cost_reduction_ratio": reduction,
        "residual_count": result.residual_count,
        **{k: v for k, v in result.stats.items() if k != "transform"},
        "T_10_initial": initial.tolist(),
        "T_10_est": result.transform.tolist(),
        "translation": result.transform[:3, 3].tolist(),
        "rpy_deg": euler.tolist(),
        "hessian_eigenvalues": hessian["eigenvalues"],
        "hessian_condition_number": hessian["condition_number"],
        "hessian_numerical_rank": hessian["numerical_rank"],
        "hessian_degenerate": hessian["degenerate"],
        "translation_block_eigenvalues": hessian["translation_block_eigenvalues"],
        "rotation_block_eigenvalues": hessian["rotation_block_eigenvalues"],
    }
    if args.eval_matrix:
        t_error, r_error = _pose_error(result.transform, load_matrix(args.eval_matrix, "reference T_10"))
        payload.update(eval_translation_error=t_error, eval_rotation_error_deg=r_error)
    if args.icp_eval:
        diag = align_frame_pair(
            field0.points,
            field1.points,
            "icp",
            t0=raw0.stamp,
            t1=raw1.stamp,
            icp_voxel_size=args.icp_voxel,
            icp_max_correspondence_distance=args.icp_max_distance,
        )
        payload.update(T_10_icp_eval=diag.transform.tolist(), icp_eval_fitness=diag.icp_fitness, icp_eval_rmse=diag.icp_rmse)
    output = Path(args.results_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "structure_registration_metrics.json").write_text(
        json.dumps(payload, indent=2, allow_nan=True), encoding="utf-8"
    )
    np.savetxt(output / "T_10_structure_field.txt", result.transform)
    np.savez_compressed(
        output / "structure_registration_debug.npz",
        source_points=field0.points,
        source_tensors=field0.tensors,
        source_confidence=field0.confidence,
        target_points=field1.points,
        target_tensors=field1.tensors,
        target_confidence=field1.confidence,
        final_jacobian=result.jacobian,
    )
    print(f"[RESULT] cost={result.initial_cost:.6g}->{result.cost:.6g}, success={result.success}")
    print(f"[RESULTS] saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

