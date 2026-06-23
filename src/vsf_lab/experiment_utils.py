from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .imu_integration import (
    estimate_relative_rotation,
    estimate_relative_translation_from_accel,
    imu_rotation_to_lidar,
)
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
        rotation_imu, actual_source = estimate_relative_rotation(
            imu_samples, t0, t1, imu_rotation_source
        )
        rotation_lidar = imu_rotation_to_lidar(rotation_imu, extrinsic[:3, :3])
        initial[:3, :3] = rotation_lidar
        if imu_use_translation:
            translation_imu = estimate_relative_translation_from_accel(
                imu_samples, t0, t1, use_orientation=True
            )
            initial[:3, 3] = extrinsic[:3, :3] @ translation_imu
        euler = Rotation.from_matrix(rotation_lidar).as_euler("xyz", degrees=True)
        diagnostics = AlignmentDiagnostics(
            transform=initial.copy(),
            imu_sample_count=_imu_samples_used(imu_samples, t0, t1),
            imu_rotation_source=actual_source,
            imu_delta_roll_deg=float(euler[0]),
            imu_delta_pitch_deg=float(euler[1]),
            imu_delta_yaw_deg=float(euler[2]),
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

