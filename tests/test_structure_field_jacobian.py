from __future__ import annotations

import numpy as np

from vsf_lab.continuous_structure_field import ContinuousStructureTensorField
from vsf_lab.observability import analyze_hessian
from vsf_lab.structure_field_registration import (
    structure_tensor_residuals_and_jacobian,
    vec_sym_3x3,
)
from vsf_lab.structure_vector import StructureField
from vsf_lab.submap import StructureKeyframe, StructureSubmap, transform_structure_field


def _tensor_from_axis(axis: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    return np.outer(axis, axis)


def _field(points: np.ndarray, tensors: np.ndarray) -> StructureField:
    eigenvectors = np.linalg.eigh(tensors)[1][:, :, -1]
    return StructureField(
        points=np.asarray(points, dtype=float),
        vectors=eigenvectors,
        tensors=np.asarray(tensors, dtype=float),
        confidence=np.ones(len(points)),
        valid=np.ones(len(points), dtype=bool),
    )


def _varying_map() -> ContinuousStructureTensorField:
    points = np.array(
        [
            [-0.8, -0.5, 0.0], [0.7, -0.4, 0.2], [-0.6, 0.8, -0.1],
            [0.9, 0.7, 0.3], [0.0, 0.0, 0.8], [0.2, -0.9, -0.6],
            [-0.9, 0.1, 0.7], [0.6, 0.3, -0.8],
        ]
    )
    axes = np.array(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, -1, 1], [-1, 1, 1]],
        dtype=float,
    )
    tensors = np.asarray([_tensor_from_axis(axis) for axis in axes])
    return ContinuousStructureTensorField.from_structure_field(
        _field(points, tensors), radius=3.0, sigma=0.9
    )


def test_continuous_field_spatial_gradient_matches_finite_difference() -> None:
    field = _varying_map()
    x = np.array([0.12, -0.08, 0.15])
    ok, _, _, analytic, _ = field.query_with_gradient(x)
    assert ok
    eps = 1e-6
    numeric = np.empty((6, 3))
    for axis in range(3):
        step = np.zeros(3)
        step[axis] = eps
        G_plus, _, ok_plus = field.query(x + step)
        G_minus, _, ok_minus = field.query(x - step)
        assert ok_plus and ok_minus
        numeric[:, axis] = (vec_sym_3x3(G_plus) - vec_sym_3x3(G_minus)) / (2 * eps)
    assert np.linalg.norm(analytic - numeric) < 1e-4


def test_pose_jacobian_matches_finite_difference_at_left_linearization() -> None:
    map_field = _varying_map()
    source_points = np.array([[0.1, -0.1, 0.1], [-0.2, 0.25, -0.15], [0.3, 0.2, 0.0]])
    source_tensors = np.asarray(
        [_tensor_from_axis([1, 0.3, 0.2]), _tensor_from_axis([0.1, 1, -0.2]), _tensor_from_axis([0.2, 0.4, 1])]
    )
    source = _field(source_points, source_tensors)
    x0 = np.zeros(6)
    residual, analytic, _ = structure_tensor_residuals_and_jacobian(
        x0, source, map_field, np.eye(4), max_points=None
    )
    eps = 1e-7
    numeric = np.empty_like(analytic)
    for column in range(6):
        step = np.zeros(6)
        step[column] = eps
        plus = structure_tensor_residuals_and_jacobian(
            step, source, map_field, np.eye(4), max_points=None
        )[0]
        minus = structure_tensor_residuals_and_jacobian(
            -step, source, map_field, np.eye(4), max_points=None
        )[0]
        numeric[:, column] = (plus - minus) / (2 * eps)
    relative_error = np.linalg.norm(analytic - numeric) / max(np.linalg.norm(numeric), 1e-12)
    assert residual.shape[0] == analytic.shape[0]
    assert relative_error < 1e-4


def test_constant_tensor_field_reports_translation_degeneracy() -> None:
    points = np.array([[x, y, z] for x in (-1.0, 0.0, 1.0) for y in (-1.0, 0.0, 1.0) for z in (-0.5, 0.5)])
    tensor = _tensor_from_axis([0, 0, 1])
    tensors = np.repeat(tensor[None, :, :], len(points), axis=0)
    structure = _field(points, tensors)
    map_field = ContinuousStructureTensorField.from_structure_field(structure, radius=5.0, sigma=2.0)
    _, J, _ = structure_tensor_residuals_and_jacobian(
        np.zeros(6), structure, map_field, np.eye(4), max_points=None
    )
    info = analyze_hessian(J, eps=1e-8)
    assert max(info["translation_block_eigenvalues"]) < 1e-8
    assert info["numerical_rank"] < 6


def test_spatially_varying_field_has_stronger_translation_constraints() -> None:
    map_field = _varying_map()
    source = _field(map_field.points.copy(), map_field.tensors.copy())
    _, J, _ = structure_tensor_residuals_and_jacobian(
        np.zeros(6), source, map_field, np.eye(4), max_points=None
    )
    info = analyze_hessian(J, eps=1e-8)
    assert max(info["translation_block_eigenvalues"]) > 1e-3


def test_sliding_submap_transforms_and_evicts_keyframes() -> None:
    tensors = np.asarray([_tensor_from_axis([1, 0, 0]), _tensor_from_axis([0, 1, 0])])
    lidar_field = _field(np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]]), tensors)
    submap = StructureSubmap(max_keyframes=2, voxel=0.05)
    for frame_idx in range(3):
        T = np.eye(4)
        T[0, 3] = float(frame_idx)
        map_field = transform_structure_field(lidar_field, T)
        submap.add_keyframe(StructureKeyframe(frame_idx, float(frame_idx), T, lidar_field, map_field))
    assert len(submap.keyframes) == 2
    merged = submap.merged_structure_field()
    assert np.min(merged.points[:, 0]) >= 1.0
    continuous = submap.build_continuous_field(radius=1.0, sigma=0.4)
    assert continuous.query(merged.points[0])[2]
