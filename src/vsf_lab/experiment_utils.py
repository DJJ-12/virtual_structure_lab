from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .imu_integration import (
    estimate_relative_rotation,
    imu_rotation_to_lidar,
)
from .imu_preintegration import ImuPreintegrationOptions, preintegrate_imu_relative_pose
from .imu_reader import ImuSample
from .repeatability import estimate_relative_transform_icp
from .rosbag_reader import PointCloudFrame


@dataclass
class AlignmentDiagnostics:
    transform: np.ndarray
    imu_sample_count: int = 0
    imu_rotation_source: str = "none"
    imu_delta_roll_deg: float = float("nan")
    imu_delta_pitch_deg: float = float("nan")
    imu_delta_yaw_deg: float = float("nan")
    icp_fitness: float = float("nan")
    icp_rmse: float = float("nan")
    imu_delta_tx: float = float("nan")
    imu_delta_ty: float = float("nan")
    imu_delta_tz: float = float("nan")
    imu_delta_translation_norm: float = float("nan")
    imu_delta_time: float = float("nan")
    imu_pose_covariance: np.ndarray | None = None
    imu_state_covariance: np.ndarray | None = None


def load_matrix(path: str, name: str = "matrix") -> np.ndarray:
    matrix = np.loadtxt(Path(path), dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a finite 4x4 text matrix: {path}")
    return matrix


def load_imu_lidar_extrinsic(mode: str, matrix_path: str | None) -> np.ndarray:
    if matrix_path:
        return load_matrix(matrix_path, "T_lidar_imu")
    if mode == "matrix":
        raise ValueError("--imu_lidar_extrinsic matrix requires --imu_lidar_matrix")
    print("[WARN] IMU-LiDAR extrinsic is identity. This is only acceptable for debugging.")
    return np.eye(4)


def print_frame_statistics(frame: PointCloudFrame, topic: str, label: str) -> None:
    count = len(frame.points)
    print(f"[{label}] topic={topic}")
    print(f"[{label}] frame_id={frame.frame_id}")
    print(f"[{label}] number of points={count}")
    if count == 0:
        print(f"[{label}] ring min/max=nan/nan")
        print(f"[{label}] time min/max=nan/nan")
        print(f"[{label}] range min/max=nan/nan")
        return
    ranges = np.linalg.norm(frame.points, axis=1)
    print(f"[{label}] ring min/max={np.min(frame.ring)}/{np.max(frame.ring)}")
    print(f"[{label}] time min/max={np.min(frame.time):.9f}/{np.max(frame.time):.9f}")
    print(f"[{label}] range min/max={np.nanmin(ranges):.3f}/{np.nanmax(ranges):.3f}")


def _imu_samples_used(samples: list[ImuSample], t0: float, t1: float) -> int:
    lower, upper = sorted((t0, t1))
    return sum(lower <= sample.stamp <= upper for sample in samples)


def parse_vec3_text(text: str | None, default: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    if text is None:
        return np.asarray(default, dtype=np.float64)
    parts = [part.strip() for part in text.replace(';', ',').split(',') if part.strip()]
    if len(parts) != 3:
        raise ValueError(f"Expected a comma-separated 3-vector, got: {text}")
    vector = np.asarray([float(part) for part in parts], dtype=np.float64)
    if not np.isfinite(vector).all():
        raise ValueError(f"Non-finite vector value: {text}")
    return vector


def make_imu_preintegration_options(args) -> ImuPreintegrationOptions:
    return ImuPreintegrationOptions(
        gravity=args.imu_gravity,
        accel_noise=args.imu_accel_noise,
        gyro_noise=args.imu_gyro_noise,
        accel_bias_rw=args.imu_accel_bias_rw,
        gyro_bias_rw=args.imu_gyro_bias_rw,
        accel_bias=parse_vec3_text(args.imu_accel_bias),
        gyro_bias=parse_vec3_text(args.imu_gyro_bias),
        initial_velocity_world=parse_vec3_text(args.imu_initial_velocity),
        initial_position_sigma=args.imu_initial_position_sigma,
        initial_velocity_sigma=args.imu_initial_velocity_sigma,
        initial_rotation_sigma=args.imu_initial_rotation_sigma,
        initial_accel_bias_sigma=args.imu_initial_accel_bias_sigma,
        initial_gyro_bias_sigma=args.imu_initial_gyro_bias_sigma,
        max_dt=args.imu_max_dt,
    )


def add_imu_preintegration_arguments(parser) -> None:
    parser.add_argument("--imu_gravity", type=float, default=9.81)
    parser.add_argument("--imu_accel_noise", type=float, default=0.10, help="accelerometer white noise, m/s^2/sqrt(Hz)")
    parser.add_argument("--imu_gyro_noise", type=float, default=0.01, help="gyro white noise, rad/s/sqrt(Hz)")
    parser.add_argument("--imu_accel_bias_rw", type=float, default=0.001, help="accelerometer bias random walk")
    parser.add_argument("--imu_gyro_bias_rw", type=float, default=0.0001, help="gyro bias random walk")
    parser.add_argument("--imu_accel_bias", default="0,0,0", help="comma-separated accel bias in IMU frame")
    parser.add_argument("--imu_gyro_bias", default="0,0,0", help="comma-separated gyro bias in IMU frame")
    parser.add_argument("--imu_initial_velocity", default="0,0,0", help="comma-separated initial velocity in world frame; required for accurate translation over long gaps")
    parser.add_argument("--imu_initial_position_sigma", type=float, default=1e-6)
    parser.add_argument("--imu_initial_velocity_sigma", type=float, default=1.0)
    parser.add_argument("--imu_initial_rotation_sigma", type=float, default=1e-3)
    parser.add_argument("--imu_initial_accel_bias_sigma", type=float, default=0.10)
    parser.add_argument("--imu_initial_gyro_bias_sigma", type=float, default=0.01)
    parser.add_argument("--imu_max_dt", type=float, default=0.05)


def align_frame_pair(
    source_points: np.ndarray,
    target_points: np.ndarray,
    mode: str,
    *,
    t0: float,
    t1: float,
    imu_samples: list[ImuSample] | None = None,
    imu_rotation_source: str = "auto",
    T_lidar_imu: np.ndarray | None = None,
    imu_use_translation: bool = False,
    imu_preintegration_options: ImuPreintegrationOptions | None = None,
    matrix: np.ndarray | None = None,
    icp_voxel_size: float = 0.3,
    icp_max_correspondence_distance: float = 1.0,
) -> AlignmentDiagnostics:
    if mode == "identity":
        return AlignmentDiagnostics(transform=np.eye(4))
    if mode == "matrix":
        if matrix is None:
            raise ValueError("matrix alignment requires a T_10 matrix")
        return AlignmentDiagnostics(transform=np.asarray(matrix, dtype=float))

    initial = np.eye(4)
    diagnostics = AlignmentDiagnostics(transform=initial)
    if mode in {"imu", "imu_icp"}:
        if not imu_samples:
            raise ValueError("IMU alignment requested, but no IMU samples are available")
        extrinsic = np.eye(4) if T_lidar_imu is None else np.asarray(T_lidar_imu, dtype=float)
        if imu_use_translation:
            preint = preintegrate_imu_relative_pose(
                imu_samples,
                t0,
                t1,
                T_lidar_imu=extrinsic,
                rotation_source=imu_rotation_source,
                options=imu_preintegration_options,
            )
            initial = preint.T_10_lidar.copy()
            actual_source = preint.rotation_source
            rotation_lidar = initial[:3, :3]
            translation_lidar = initial[:3, 3]
            pose_cov = preint.pose_covariance_6x6
            state_cov = preint.covariance_15x15
            delta_time = preint.delta_time
            sample_count = preint.sample_count
        else:
            rotation_imu, actual_source = estimate_relative_rotation(
                imu_samples, t0, t1, imu_rotation_source
            )
            rotation_lidar = imu_rotation_to_lidar(rotation_imu, extrinsic[:3, :3])
            translation_lidar = np.zeros(3, dtype=float)
            initial[:3, :3] = rotation_lidar
            initial[:3, 3] = translation_lidar
            pose_cov = None
            state_cov = None
            delta_time = float(t1 - t0)
            sample_count = _imu_samples_used(imu_samples, t0, t1)
        euler = Rotation.from_matrix(rotation_lidar).as_euler("xyz", degrees=True)
        diagnostics = AlignmentDiagnostics(
            transform=initial.copy(),
            imu_sample_count=sample_count,
            imu_rotation_source=actual_source,
            imu_delta_roll_deg=float(euler[0]),
            imu_delta_pitch_deg=float(euler[1]),
            imu_delta_yaw_deg=float(euler[2]),
            imu_delta_tx=float(translation_lidar[0]),
            imu_delta_ty=float(translation_lidar[1]),
            imu_delta_tz=float(translation_lidar[2]),
            imu_delta_translation_norm=float(np.linalg.norm(translation_lidar)),
            imu_delta_time=float(delta_time),
            imu_pose_covariance=pose_cov,
            imu_state_covariance=state_cov,
        )
        if mode == "imu":
            return diagnostics

    if mode in {"icp", "imu_icp"}:
        transform, fitness, rmse = estimate_relative_transform_icp(
            source_points,
            target_points,
            voxel_size=icp_voxel_size,
            max_correspondence_distance=icp_max_correspondence_distance,
            initial_transform=initial,
            return_diagnostics=True,
        )
        diagnostics.transform = transform
        diagnostics.icp_fitness = fitness
        diagnostics.icp_rmse = rmse
        return diagnostics
    raise ValueError(f"Unknown alignment mode: {mode}")

