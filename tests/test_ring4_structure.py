from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from vsf_lab.continuous_structure_field import ContinuousStructureTensorField
from vsf_lab.range_structure import compute_cancellation_confidence, compute_ring4_structure_field
from vsf_lab.repeatability import compute_repeatability
from vsf_lab.structure_downsample import voxel_downsample_structure_field


def _organized_plane(n_scan: int = 8, horizon: int = 24):
    points = []
    rings = []
    cols = []
    for r in range(n_scan):
        for c in range(horizon):
            points.append([0.1 * c, 0.1 * r, 5.0])
            rings.append(r)
            cols.append(c)
    return np.asarray(points, dtype=float), np.asarray(rings, dtype=np.int32), np.asarray(cols, dtype=np.int32)


def test_ring4_plane_structure_confident_and_tensor_normalized() -> None:
    points, rings, cols = _organized_plane()
    field = compute_ring4_structure_field(
        points,
        rings,
        n_scan=8,
        horizon_scan=24,
        col=cols,
        min_confidence=0.0,
        orient_to_view=True,
    )
    valid = np.flatnonzero(field.valid)
    assert len(valid) > 50
    # The plane is z=constant; view orientation may make it +z or -z, so use abs.
    z_axis = np.array([0.0, 0.0, 1.0])
    assert np.median(np.abs(field.vectors[valid] @ z_axis)) > 0.99
    traces = np.trace(field.tensors[valid], axis1=1, axis2=2)
    np.testing.assert_allclose(traces, 1.0, atol=1e-10)
    assert float(np.median(field.confidence[valid])) > 0.99


def test_cancellation_confidence_detects_vector_cancellation() -> None:
    b = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
        ]
    )
    assert compute_cancellation_confidence(b) < 1e-6
    b_same = np.array([[1.0, 0.0, 0.0]] * 4)
    assert compute_cancellation_confidence(b_same) > 0.99


def test_structure_voxel_downsample_preserves_tensor_properties() -> None:
    points, rings, cols = _organized_plane()
    field = compute_ring4_structure_field(
        points, rings, n_scan=8, horizon_scan=24, col=cols, min_confidence=0.0
    )
    ds = voxel_downsample_structure_field(field, voxel_size=0.25)
    assert len(ds.points) > 0
    assert np.all(ds.valid)
    traces = np.trace(ds.tensors, axis1=1, axis2=2)
    np.testing.assert_allclose(traces, 1.0, atol=1e-10)
    np.testing.assert_allclose(ds.tensors, np.swapaxes(ds.tensors, 1, 2), atol=1e-12)


def test_tensor_repeatability_under_known_rotation() -> None:
    points, rings, cols = _organized_plane(n_scan=8, horizon=30)
    field0 = compute_ring4_structure_field(
        points, rings, n_scan=8, horizon_scan=30, col=cols, min_confidence=0.0
    )
    R = Rotation.from_euler("z", 3.0, degrees=True).as_matrix()
    t = np.array([0.02, -0.01, 0.0])
    points1 = points @ R.T + t
    field1 = compute_ring4_structure_field(
        points1, rings, n_scan=8, horizon_scan=30, col=cols, min_confidence=0.0
    )
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    result = compute_repeatability(field0, field1, T, match_radius=0.05)
    assert result.matched_count > 100
    assert result.median_tensor_score > 0.95


def test_continuous_structure_field_query() -> None:
    points, rings, cols = _organized_plane()
    field = compute_ring4_structure_field(
        points, rings, n_scan=8, horizon_scan=24, col=cols, min_confidence=0.0
    )
    ds = voxel_downsample_structure_field(field, voxel_size=0.25)
    continuous = ContinuousStructureTensorField.from_structure_field(
        ds, radius=0.5, sigma=0.25
    )
    G, s, ok = continuous.query(ds.points[0])
    assert ok
    assert s > 0.0
    np.testing.assert_allclose(G, G.T, atol=1e-12)
    np.testing.assert_allclose(np.trace(G), 1.0, atol=1e-10)


def test_structure_residual_dimension_is_fixed_when_support_changes():
    from vsf_lab.continuous_structure_field import ContinuousStructureTensorField
    from vsf_lab.structure_vector import StructureField
    from vsf_lab.se3_utils import rt_to_matrix
    from vsf_lab.se3_utils import matrix_to_xi
    from vsf_lab.structure_field_registration import structure_tensor_residuals
    from scipy.spatial.transform import Rotation

    points = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]], dtype=np.float64)
    g = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    G = np.einsum("ni,nj->nij", g, g)
    source = StructureField(
        points=points,
        vectors=g,
        tensors=G,
        confidence=np.ones(2, dtype=np.float64),
        valid=np.ones(2, dtype=bool),
    )
    target = StructureField(
        points=np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
        vectors=g[:1],
        tensors=G[:1],
        confidence=np.ones(1, dtype=np.float64),
        valid=np.ones(1, dtype=bool),
    )
    field = ContinuousStructureTensorField.from_structure_field(target, radius=1.0, sigma=0.5)
    r0 = structure_tensor_residuals(np.zeros(6), source, field, lambda_support=0.1, max_points=None)
    T = rt_to_matrix(Rotation.from_rotvec([0.0, 0.0, 0.1]).as_matrix(), np.array([0.2, 0.0, 0.0]))
    r1 = structure_tensor_residuals(matrix_to_xi(T), source, field, lambda_support=0.1, max_points=None)
    # Only the point supported at the fixed linearization base contributes six
    # tensor rows; a currently invalid query becomes six zero rows.
    assert len(r0) == 6
    assert len(r1) == 6


def test_imu_preintegration_constant_acceleration_translation_and_covariance():
    from vsf_lab.imu_reader import ImuSample
    from vsf_lab.imu_preintegration import ImuPreintegrationOptions, preintegrate_imu_relative_pose

    samples = []
    for k in range(11):
        t = 0.1 * k
        samples.append(
            ImuSample(
                stamp=t,
                frame_id="imu_link",
                orientation_xyzw=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
                angular_velocity=np.zeros(3, dtype=np.float64),
                linear_acceleration=np.array([1.0, 0.0, 9.81], dtype=np.float64),
            )
        )
    opts = ImuPreintegrationOptions(
        initial_velocity_world=np.zeros(3),
        accel_noise=0.01,
        gyro_noise=0.001,
        initial_velocity_sigma=0.0,
        initial_position_sigma=0.0,
        initial_rotation_sigma=0.0,
        initial_accel_bias_sigma=0.0,
        initial_gyro_bias_sigma=0.0,
    )
    result = preintegrate_imu_relative_pose(samples, 0.0, 1.0, options=opts)
    # World displacement is +0.5 m in x; transform from frame0 to frame1 has -0.5 m.
    np.testing.assert_allclose(result.displacement_world, np.array([0.5, 0.0, 0.0]), atol=1e-6)
    np.testing.assert_allclose(result.T_10_imu[:3, 3], np.array([-0.5, 0.0, 0.0]), atol=1e-6)
    assert result.covariance_15x15.shape == (15, 15)
    assert result.pose_covariance_6x6.shape == (6, 6)
    assert np.all(np.diag(result.pose_covariance_6x6) >= 0.0)
