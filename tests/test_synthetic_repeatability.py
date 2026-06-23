from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from vsf_lab.experiment_utils import align_frame_pair
from vsf_lab.imu_reader import ImuSample
from vsf_lab.repeatability import compute_repeatability
from vsf_lab.structure_vector import compute_virtual_structure_vectors


def _structured_random_points(seed: int = 7, count: int = 600) -> np.ndarray:
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-2.0, 2.0, size=(count, 2))
    z = 0.12 * xy[:, 0] ** 2 + 0.06 * xy[:, 1] + rng.normal(0.0, 0.005, count)
    return np.column_stack((xy, z + 4.0))


def _field(points: np.ndarray):
    return compute_virtual_structure_vectors(
        points, radius=0.65, max_neighbors=16, min_neighbors=6
    )


def test_synthetic_repeatability() -> None:
    points0 = _structured_random_points()
    rotation = Rotation.from_euler("xyz", [1.5, -2.0, 3.0], degrees=True).as_matrix()
    translation = np.array([0.01, -0.015, 0.005])
    points1 = points0 @ rotation.T + translation
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation

    result = compute_repeatability(_field(points0), _field(points1), transform, 0.05)

    assert result.matched_count > 300
    assert result.median_score > 0.9
    assert result.ratio_angle_lt_15deg > 0.7


def test_imu_rotation_prior_pipeline() -> None:
    points0 = _structured_random_points(seed=11)
    rotation_10_imu = Rotation.from_euler(
        "xyz", [2.0, -1.0, 4.0], degrees=True
    ).as_matrix()
    rotation_lidar_imu = Rotation.from_euler("z", 18.0, degrees=True).as_matrix()
    expected_rotation_lidar = (
        rotation_lidar_imu @ rotation_10_imu @ rotation_lidar_imu.T
    )
    points1 = points0 @ expected_rotation_lidar.T

    # For R_WI0=I, choose R_WI1=R_10.T so R_WI1.T @ R_WI0=R_10.
    samples = [
        ImuSample(
            stamp=10.0,
            frame_id="imu_link",
            orientation_xyzw=Rotation.identity().as_quat(),
            angular_velocity=np.zeros(3),
            linear_acceleration=np.array([0.0, 0.0, 9.81]),
        ),
        ImuSample(
            stamp=10.1,
            frame_id="imu_link",
            orientation_xyzw=Rotation.from_matrix(rotation_10_imu.T).as_quat(),
            angular_velocity=np.zeros(3),
            linear_acceleration=np.array([0.0, 0.0, 9.81]),
        ),
    ]
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = rotation_lidar_imu
    alignment = align_frame_pair(
        points0,
        points1,
        "imu",
        t0=10.0,
        t1=10.1,
        imu_samples=samples,
        imu_rotation_source="orientation",
        T_lidar_imu=extrinsic,
    )

    np.testing.assert_allclose(
        alignment.transform[:3, :3], expected_rotation_lidar, atol=1e-10
    )
    np.testing.assert_allclose(alignment.transform[:3, 3], 0.0, atol=1e-12)
    result = compute_repeatability(
        _field(points0), _field(points1), alignment.transform, match_radius=0.03
    )
    assert result.median_score > 0.95
    assert result.ratio_angle_lt_15deg > 0.9

