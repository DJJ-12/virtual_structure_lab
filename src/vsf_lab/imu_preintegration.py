from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .imu_integration import (
    _orientation_at,
    _interpolated_vector_samples,
    estimate_relative_rotation,
    imu_rotation_to_lidar,
)
from .imu_reader import ImuSample


def _skew(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(3)
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )


def _symmetrize_psd(P: np.ndarray, min_diag: float = 1e-18) -> np.ndarray:
    P = 0.5 * (P + P.T)
    diagonal = np.diag(P).copy()
    diagonal[diagonal < min_diag] = min_diag
    P[np.diag_indices_from(P)] = diagonal
    return P


def _parse_vec3(value: np.ndarray | list[float] | tuple[float, ...] | None, default: float = 0.0) -> np.ndarray:
    if value is None:
        return np.full(3, default, dtype=np.float64)
    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    if vector.size != 3 or not np.isfinite(vector).all():
        raise ValueError("Expected a finite 3-vector")
    return vector.astype(np.float64)


@dataclass
class ImuPreintegrationOptions:
    gravity: float = 9.81
    accel_noise: float = 0.10          # m/s^2 / sqrt(Hz), tune for your IMU
    gyro_noise: float = 0.01           # rad/s / sqrt(Hz), tune for your IMU
    accel_bias_rw: float = 0.001       # m/s^2 / sqrt(Hz)
    gyro_bias_rw: float = 0.0001       # rad/s / sqrt(Hz)
    accel_bias: np.ndarray | None = None
    gyro_bias: np.ndarray | None = None
    initial_velocity_world: np.ndarray | None = None
    initial_position_sigma: float = 1e-6
    initial_velocity_sigma: float = 1.0
    initial_rotation_sigma: float = 1e-3
    initial_accel_bias_sigma: float = 0.10
    initial_gyro_bias_sigma: float = 0.01
    max_dt: float = 0.05


@dataclass
class ImuPreintegrationResult:
    T_10_imu: np.ndarray
    T_10_lidar: np.ndarray
    covariance_15x15: np.ndarray
    pose_covariance_6x6: np.ndarray
    displacement_world: np.ndarray
    velocity_world: np.ndarray
    delta_time: float
    sample_count: int
    rotation_source: str
    initial_velocity_world: np.ndarray


def _build_time_grid(samples: list[ImuSample], t0: float, t1: float, max_dt: float) -> np.ndarray:
    if t1 <= t0:
        raise ValueError("IMU preintegration requires t1 > t0")
    inside = [sample.stamp for sample in samples if t0 < sample.stamp < t1]
    times = np.unique(np.asarray([t0, *inside, t1], dtype=np.float64))
    if max_dt > 0:
        refined: list[float] = [float(times[0])]
        for a, b in zip(times[:-1], times[1:]):
            dt = float(b - a)
            if dt <= 0:
                continue
            pieces = max(1, int(np.ceil(dt / max_dt)))
            for k in range(1, pieces + 1):
                refined.append(float(a + dt * k / pieces))
        times = np.unique(np.asarray(refined, dtype=np.float64))
    return times


def preintegrate_imu_relative_pose(
    imu_samples: list[ImuSample],
    t0: float,
    t1: float,
    *,
    T_lidar_imu: np.ndarray | None = None,
    rotation_source: str = "auto",
    options: ImuPreintegrationOptions | None = None,
) -> ImuPreintegrationResult:
    """ESKF-style IMU relative-pose propagation for an initial guess.

    The returned transform T_10 maps coordinates from the source frame at t0 to
    the target frame at t1. IMU integration is intended as an initial guess for
    the pure structure-field optimizer. It is not inserted into the optimizer as
    a residual.

    Important limitation: IMU acceleration alone cannot recover translation
    under constant velocity unless the initial velocity is known. Provide a
    realistic initial_velocity_world or another odometry prior for large frame
    gaps. The covariance reflects the configured noise and initial uncertainty;
    tune these parameters for your IMU.
    """
    if not imu_samples:
        raise ValueError("No IMU samples were provided")
    if t1 < t0:
        inverse = preintegrate_imu_relative_pose(
            imu_samples,
            t1,
            t0,
            T_lidar_imu=T_lidar_imu,
            rotation_source=rotation_source,
            options=options,
        )
        T_inv_imu = np.linalg.inv(inverse.T_10_imu)
        T_li = np.eye(4) if T_lidar_imu is None else np.asarray(T_lidar_imu, dtype=np.float64)
        T_inv_lidar = T_li @ T_inv_imu @ np.linalg.inv(T_li)
        return ImuPreintegrationResult(
            T_10_imu=T_inv_imu,
            T_10_lidar=T_inv_lidar,
            covariance_15x15=inverse.covariance_15x15,
            pose_covariance_6x6=inverse.pose_covariance_6x6,
            displacement_world=-inverse.displacement_world,
            velocity_world=-inverse.velocity_world,
            delta_time=-inverse.delta_time,
            sample_count=inverse.sample_count,
            rotation_source=inverse.rotation_source,
            initial_velocity_world=-inverse.initial_velocity_world,
        )
    if t1 == t0:
        T = np.eye(4, dtype=np.float64)
        return ImuPreintegrationResult(
            T_10_imu=T,
            T_10_lidar=T.copy(),
            covariance_15x15=np.zeros((15, 15), dtype=np.float64),
            pose_covariance_6x6=np.zeros((6, 6), dtype=np.float64),
            displacement_world=np.zeros(3),
            velocity_world=np.zeros(3),
            delta_time=0.0,
            sample_count=0,
            rotation_source="none",
            initial_velocity_world=np.zeros(3),
        )

    opts = options or ImuPreintegrationOptions()
    accel_bias = _parse_vec3(opts.accel_bias, 0.0)
    gyro_bias = _parse_vec3(opts.gyro_bias, 0.0)
    velocity = _parse_vec3(opts.initial_velocity_world, 0.0).copy()
    initial_velocity = velocity.copy()
    position = np.zeros(3, dtype=np.float64)

    # Estimate relative rotation independently. Translation propagation uses
    # absolute IMU orientation when it is available because gravity removal needs
    # a world frame. With this dataset, orientation is present and valid.
    R_10_imu, actual_rotation_source = estimate_relative_rotation(
        imu_samples, t0, t1, rotation_source
    )
    R_w_i0 = _orientation_at(imu_samples, t0).as_matrix()
    R_w_i1 = _orientation_at(imu_samples, t1).as_matrix()

    times = _build_time_grid(imu_samples, t0, t1, opts.max_dt)
    _, accelerations = _interpolated_vector_samples(imu_samples, t0, t1, "linear_acceleration")
    _, angular_velocities = _interpolated_vector_samples(imu_samples, t0, t1, "angular_velocity")
    # The helper returns values on its own time grid. Interpolate explicitly to
    # the refined grid to keep covariance and state propagation aligned.
    source_times = np.array([sample.stamp for sample in sorted(imu_samples, key=lambda s: s.stamp)])
    source_acc = np.array([sample.linear_acceleration for sample in sorted(imu_samples, key=lambda s: s.stamp)])
    source_gyro = np.array([sample.angular_velocity for sample in sorted(imu_samples, key=lambda s: s.stamp)])
    acc_grid = np.column_stack([np.interp(times, source_times, source_acc[:, k]) for k in range(3)])
    gyro_grid = np.column_stack([np.interp(times, source_times, source_gyro[:, k]) for k in range(3)])

    P = np.zeros((15, 15), dtype=np.float64)
    P[0:3, 0:3] = np.eye(3) * opts.initial_position_sigma**2
    P[3:6, 3:6] = np.eye(3) * opts.initial_velocity_sigma**2
    P[6:9, 6:9] = np.eye(3) * opts.initial_rotation_sigma**2
    P[9:12, 9:12] = np.eye(3) * opts.initial_accel_bias_sigma**2
    P[12:15, 12:15] = np.eye(3) * opts.initial_gyro_bias_sigma**2

    Qc = np.diag(
        [opts.accel_noise**2] * 3
        + [opts.gyro_noise**2] * 3
        + [opts.accel_bias_rw**2] * 3
        + [opts.gyro_bias_rw**2] * 3
    ).astype(np.float64)

    g_world = np.array([0.0, 0.0, opts.gravity], dtype=np.float64)
    for idx, dt in enumerate(np.diff(times)):
        dt = float(dt)
        if dt <= 0:
            continue
        stamp_mid = 0.5 * (times[idx] + times[idx + 1])
        acc_body = 0.5 * (acc_grid[idx] + acc_grid[idx + 1]) - accel_bias
        gyro_body = 0.5 * (gyro_grid[idx] + gyro_grid[idx + 1]) - gyro_bias
        R_w_i = _orientation_at(imu_samples, stamp_mid).as_matrix()
        acc_world = R_w_i @ acc_body - g_world

        position = position + velocity * dt + 0.5 * acc_world * dt * dt
        velocity = velocity + acc_world * dt

        A = np.zeros((15, 15), dtype=np.float64)
        A[0:3, 3:6] = np.eye(3)
        A[3:6, 6:9] = -R_w_i @ _skew(acc_body)
        A[3:6, 9:12] = -R_w_i
        A[6:9, 6:9] = -_skew(gyro_body)
        A[6:9, 12:15] = -np.eye(3)

        L = np.zeros((15, 12), dtype=np.float64)
        L[3:6, 0:3] = -R_w_i
        L[6:9, 3:6] = -np.eye(3)
        L[9:12, 6:9] = np.eye(3)
        L[12:15, 9:12] = np.eye(3)

        Phi = np.eye(15) + A * dt
        Qd = L @ Qc @ L.T * dt
        P = Phi @ P @ Phi.T + Qd
        P = _symmetrize_psd(P)

    T_imu = np.eye(4, dtype=np.float64)
    T_imu[:3, :3] = R_10_imu
    T_imu[:3, 3] = -R_w_i1.T @ position

    T_li = np.eye(4, dtype=np.float64) if T_lidar_imu is None else np.asarray(T_lidar_imu, dtype=np.float64)
    if T_li.shape != (4, 4):
        raise ValueError("T_lidar_imu must be 4x4")
    T_lidar = T_li @ T_imu @ np.linalg.inv(T_li)

    J_pose = np.zeros((6, 15), dtype=np.float64)
    J_pose[0:3, 0:3] = -R_w_i1.T
    J_pose[3:6, 6:9] = R_w_i1.T
    pose_cov = _symmetrize_psd(J_pose @ P @ J_pose.T)

    used = sum(min(t0, t1) <= sample.stamp <= max(t0, t1) for sample in imu_samples)
    return ImuPreintegrationResult(
        T_10_imu=T_imu,
        T_10_lidar=T_lidar,
        covariance_15x15=P,
        pose_covariance_6x6=pose_cov,
        displacement_world=position.copy(),
        velocity_world=velocity.copy(),
        delta_time=float(t1 - t0),
        sample_count=int(used),
        rotation_source=actual_rotation_source,
        initial_velocity_world=initial_velocity,
    )
