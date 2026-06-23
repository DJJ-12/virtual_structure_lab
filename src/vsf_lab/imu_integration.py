from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .imu_reader import ImuSample


def _sorted_samples(samples: list[ImuSample]) -> list[ImuSample]:
    return sorted(samples, key=lambda sample: sample.stamp)


def _valid_orientation_samples(samples: list[ImuSample]) -> list[ImuSample]:
    valid = []
    for sample in _sorted_samples(samples):
        quaternion = np.asarray(sample.orientation_xyzw, dtype=float)
        norm = np.linalg.norm(quaternion)
        if np.isfinite(quaternion).all() and norm > 1e-8:
            valid.append(sample)
    return valid


def _orientation_at(samples: list[ImuSample], stamp: float) -> Rotation:
    valid = _valid_orientation_samples(samples)
    if not valid:
        raise ValueError("No valid, non-zero IMU orientation is available")
    times = np.array([sample.stamp for sample in valid], dtype=float)
    quaternions = np.array(
        [sample.orientation_xyzw / np.linalg.norm(sample.orientation_xyzw) for sample in valid]
    )
    if len(valid) == 1 or stamp <= times[0]:
        return Rotation.from_quat(quaternions[0])
    if stamp >= times[-1]:
        return Rotation.from_quat(quaternions[-1])
    upper = int(np.searchsorted(times, stamp, side="right"))
    lower = upper - 1
    if times[upper] <= times[lower]:
        return Rotation.from_quat(quaternions[lower])
    return Slerp(
        times[[lower, upper]], Rotation.from_quat(quaternions[[lower, upper]])
    )([stamp])[0]


def estimate_relative_rotation_from_orientation(
    imu_samples: list[ImuSample],
    t0: float,
    t1: float,
) -> np.ndarray:
    """Return R_I1_I0 = R_WI1.T @ R_WI0 using interpolated orientations."""
    if not imu_samples:
        raise ValueError("No IMU samples were provided")
    rotation_w_i0 = _orientation_at(imu_samples, t0)
    rotation_w_i1 = _orientation_at(imu_samples, t1)
    return rotation_w_i1.inv().as_matrix() @ rotation_w_i0.as_matrix()


def _interpolated_vector_samples(
    samples: list[ImuSample], t0: float, t1: float, attribute: str
) -> tuple[np.ndarray, np.ndarray]:
    ordered = _sorted_samples(samples)
    if not ordered:
        raise ValueError("No IMU samples were provided")
    source_times = np.array([sample.stamp for sample in ordered], dtype=float)
    source_values = np.array([getattr(sample, attribute) for sample in ordered], dtype=float)
    if not np.isfinite(source_values).all():
        raise ValueError(f"Non-finite IMU values in {attribute}")
    inside = source_times[(source_times > t0) & (source_times < t1)]
    times = np.unique(np.concatenate(([t0], inside, [t1])))
    values = np.column_stack(
        [np.interp(times, source_times, source_values[:, axis]) for axis in range(3)]
    )
    return times, values


def estimate_relative_rotation_from_gyro(
    imu_samples: list[ImuSample],
    t0: float,
    t1: float,
) -> np.ndarray:
    """Integrate body rates and return the coordinate rotation from I0 to I1."""
    if t1 == t0:
        return np.eye(3)
    if t1 < t0:
        return estimate_relative_rotation_from_gyro(imu_samples, t1, t0).T
    times, angular_velocities = _interpolated_vector_samples(
        imu_samples, t0, t1, "angular_velocity"
    )
    rotation_i_current_i0 = np.eye(3)
    for index, dt in enumerate(np.diff(times)):
        omega = 0.5 * (angular_velocities[index] + angular_velocities[index + 1])
        # A body rotating by +omega maps coordinates in the old body frame to
        # the new body frame with the inverse incremental rotation.
        incremental = Rotation.from_rotvec(-omega * dt).as_matrix()
        rotation_i_current_i0 = incremental @ rotation_i_current_i0
    return rotation_i_current_i0


def estimate_relative_translation_from_accel(
    imu_samples: list[ImuSample],
    t0: float,
    t1: float,
    use_orientation: bool = True,
    gravity: float = 9.81,
) -> np.ndarray:
    """Debug-only zero-velocity, zero-bias acceleration double integration.

    The returned translation maps coordinates at I0 into I1, matching R_I1_I0.
    """
    if t1 == t0:
        return np.zeros(3)
    if t1 < t0:
        raise ValueError("Acceleration translation integration requires t1 >= t0")
    times, accelerations = _interpolated_vector_samples(
        imu_samples, t0, t1, "linear_acceleration"
    )
    world_accelerations = np.empty_like(accelerations)
    if use_orientation:
        for index, stamp in enumerate(times):
            world_accelerations[index] = _orientation_at(imu_samples, stamp).apply(
                accelerations[index]
            )
    else:
        world_accelerations[:] = accelerations
    world_accelerations -= np.array([0.0, 0.0, gravity])

    velocity = np.zeros(3)
    displacement = np.zeros(3)
    for index, dt in enumerate(np.diff(times)):
        acceleration = 0.5 * (
            world_accelerations[index] + world_accelerations[index + 1]
        )
        displacement += velocity * dt + 0.5 * acceleration * dt * dt
        velocity += acceleration * dt

    if use_orientation:
        rotation_w_i1 = _orientation_at(imu_samples, t1)
        return -rotation_w_i1.inv().apply(displacement)
    return -displacement


def imu_rotation_to_lidar(
    rotation_10_imu: np.ndarray, rotation_lidar_imu: np.ndarray
) -> np.ndarray:
    rotation_10_imu = np.asarray(rotation_10_imu, dtype=float)
    rotation_lidar_imu = np.asarray(rotation_lidar_imu, dtype=float)
    return rotation_lidar_imu @ rotation_10_imu @ rotation_lidar_imu.T


def estimate_relative_rotation(
    imu_samples: list[ImuSample],
    t0: float,
    t1: float,
    source: str = "auto",
) -> tuple[np.ndarray, str]:
    """Select orientation, gyro, or automatic orientation-to-gyro fallback."""
    if source not in {"orientation", "gyro", "auto"}:
        raise ValueError(f"Unknown IMU rotation source: {source}")
    if source == "gyro":
        return estimate_relative_rotation_from_gyro(imu_samples, t0, t1), "gyro"
    try:
        return estimate_relative_rotation_from_orientation(imu_samples, t0, t1), "orientation"
    except ValueError:
        if source == "orientation":
            raise
        return estimate_relative_rotation_from_gyro(imu_samples, t0, t1), "gyro"
