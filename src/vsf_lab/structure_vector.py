from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class StructureField:
    """Per-point virtual structure representation.

    points:      [N, 3] point coordinates.
    vectors:     [N, 3] unit virtual structure direction g_i.
    tensors:     [N, 3, 3] structure tensor G_i = g_i g_i^T or averaged tensors.
    confidence:  [N] confidence s_i in [0, 1].
    valid:       [N] whether the structure estimate is usable.
    ring/col:    optional range-image row/column indices.
    """

    points: np.ndarray
    vectors: np.ndarray
    tensors: np.ndarray
    confidence: np.ndarray
    valid: np.ndarray
    ring: np.ndarray | None = None
    col: np.ndarray | None = None


def tensors_from_vectors(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[1] != 3:
        raise ValueError("vectors must have shape [N, 3]")
    return np.einsum("ni,nj->nij", vectors, vectors)


def _empty_field(
    points: np.ndarray,
    ring: np.ndarray | None = None,
    col: np.ndarray | None = None,
) -> StructureField:
    count = len(points)
    return StructureField(
        points=np.asarray(points, dtype=np.float64),
        vectors=np.zeros((count, 3), dtype=np.float64),
        tensors=np.zeros((count, 3, 3), dtype=np.float64),
        confidence=np.zeros(count, dtype=np.float64),
        valid=np.zeros(count, dtype=bool),
        ring=None if ring is None else np.asarray(ring, dtype=np.int32),
        col=None if col is None else np.asarray(col, dtype=np.int32),
    )


def _set_direction(field: StructureField, index: int, direction: np.ndarray, confidence: float) -> None:
    direction = np.asarray(direction, dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if norm <= 0 or not np.isfinite(norm):
        return
    g = direction / norm
    field.vectors[index] = g
    field.tensors[index] = np.outer(g, g)
    field.confidence[index] = float(np.clip(confidence, 0.0, 1.0))
    field.valid[index] = True


def compute_virtual_structure_vectors(
    points: np.ndarray,
    radius: float = 0.8,
    max_neighbors: int = 16,
    min_neighbors: int = 6,
    sensor_origin: np.ndarray | None = None,
) -> StructureField:
    """Compute the original radius-neighborhood virtual structure baseline.

    The primary new algorithm is the ring-image four-neighborhood method in
    range_structure.py. This function is kept as a radius-neighborhood baseline.
    It now also fills tensors with G_i = g_i g_i^T.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape [N, 3]")
    if not np.isfinite(points).all():
        raise ValueError("points must be finite; call filter_points first")
    if radius <= 0:
        raise ValueError("radius must be positive")
    if min_neighbors < 2 or max_neighbors < min_neighbors:
        raise ValueError("Expected 2 <= min_neighbors <= max_neighbors")
    origin = np.zeros(3) if sensor_origin is None else np.asarray(sensor_origin, dtype=float)
    if origin.shape != (3,):
        raise ValueError("sensor_origin must have shape [3]")

    field = _empty_field(points)
    if len(points) == 0:
        return field

    tree = cKDTree(points)
    eps = np.finfo(np.float64).eps * 64
    for index, center in enumerate(points):
        neighbor_indices = tree.query_ball_point(center, radius)
        neighbor_indices = [j for j in neighbor_indices if j != index]
        if len(neighbor_indices) < min_neighbors:
            continue

        relative = points[neighbor_indices] - center
        squared_distances = np.einsum("ij,ij->i", relative, relative)
        order = np.argsort(squared_distances)[:max_neighbors]
        relative = relative[order]
        squared_distances = squared_distances[order]

        a_indices, b_indices = np.triu_indices(len(relative), k=1)
        crosses = np.cross(relative[a_indices], relative[b_indices])
        norms = np.linalg.norm(crosses, axis=1)
        usable = norms > eps
        if not np.any(usable):
            continue
        directions = crosses[usable] / norms[usable, None]
        a_indices = a_indices[usable]
        b_indices = b_indices[usable]

        view_direction = origin - center
        if np.linalg.norm(view_direction) > eps:
            flip = (directions @ view_direction) < 0.0
            directions[flip] *= -1.0

        weights = np.exp(
            -(squared_distances[a_indices] + squared_distances[b_indices])
            / (2.0 * radius * radius)
        )
        weighted_sum = np.sum(weights[:, None] * directions, axis=0)
        sum_norm = float(np.linalg.norm(weighted_sum))
        weight_sum = float(np.sum(weights))
        if sum_norm <= eps or weight_sum <= eps:
            continue

        _set_direction(field, index, weighted_sum, sum_norm / (weight_sum + eps))
    return field


def compute_pca_normals_baseline(
    points: np.ndarray,
    radius: float = 0.8,
    max_neighbors: int = 16,
    min_neighbors: int = 6,
    sensor_origin: np.ndarray | None = None,
) -> StructureField:
    """PCA normal baseline for comparison; this is not the primary algorithm."""
    points = np.asarray(points, dtype=np.float64)
    origin = np.zeros(3) if sensor_origin is None else np.asarray(sensor_origin, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape [N, 3]")
    field = _empty_field(points)
    if len(points) == 0:
        return field
    tree = cKDTree(points)
    eps = np.finfo(np.float64).eps * 64
    for index, center in enumerate(points):
        neighbors = [j for j in tree.query_ball_point(center, radius) if j != index]
        if len(neighbors) < min_neighbors:
            continue
        distances = np.linalg.norm(points[neighbors] - center, axis=1)
        neighbors = np.asarray(neighbors)[np.argsort(distances)[:max_neighbors]]
        offsets = points[neighbors] - np.mean(points[neighbors], axis=0)
        covariance = offsets.T @ offsets / max(len(offsets), 1)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        normal = eigenvectors[:, 0]
        if np.dot(normal, origin - center) < 0:
            normal = -normal
        total = float(np.sum(np.maximum(eigenvalues, 0.0)))
        if total <= eps:
            continue
        _set_direction(field, index, normal, 1.0 - eigenvalues[0] / total)
    return field
