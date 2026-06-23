from __future__ import annotations

import numpy as np

from .structure_vector import StructureField, _empty_field


def infer_n_scan_from_rings(rings: np.ndarray) -> int:
    """Infer vertical scan count from PointCloud2 ring ids.

    The /cx/cloud bag provides a uint16 ``ring`` field. For a 16-beam lidar,
    rings are normally 0..15, so this returns max(ring)+1.
    """
    rings = np.asarray(rings, dtype=np.int32)
    if rings.size == 0:
        raise ValueError("Cannot infer n_scan from an empty ring array")
    valid = rings[rings >= 0]
    if valid.size == 0:
        raise ValueError("Cannot infer n_scan: no non-negative ring ids")
    return int(np.max(valid)) + 1


def compute_horizon_col(
    points: np.ndarray,
    horizon_scan: int,
    col_angle_mode: str = "xy",
) -> np.ndarray:
    """Compute horizontal range-image column from xyz points.

    col_angle_mode='xy' uses atan2(y, x). col_angle_mode='yx' uses atan2(x, y),
    which is closer to the convention in some LIO-SAM image-projection code.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape [N, 3]")
    if horizon_scan <= 0:
        raise ValueError("horizon_scan must be positive")
    if col_angle_mode == "xy":
        angles = np.arctan2(points[:, 1], points[:, 0])
    elif col_angle_mode == "yx":
        angles = np.arctan2(points[:, 0], points[:, 1])
    else:
        raise ValueError("col_angle_mode must be 'xy' or 'yx'")
    angles = np.mod(angles, 2.0 * np.pi)
    cols = np.floor(angles / (2.0 * np.pi) * horizon_scan).astype(np.int32)
    return np.clip(cols, 0, horizon_scan - 1)


def build_ring_image_index(
    points: np.ndarray,
    rings: np.ndarray,
    cols: np.ndarray,
    n_scan: int,
    horizon_scan: int,
) -> np.ndarray:
    """Build index_image[ring, col] -> point index, keeping closest point per cell."""
    points = np.asarray(points, dtype=np.float64)
    rings = np.asarray(rings, dtype=np.int32)
    cols = np.asarray(cols, dtype=np.int32)
    if len(points) != len(rings) or len(points) != len(cols):
        raise ValueError("points, rings, and cols must have the same length")
    if n_scan <= 1 or horizon_scan <= 1:
        raise ValueError("n_scan and horizon_scan must be greater than 1")

    index_image = -np.ones((n_scan, horizon_scan), dtype=np.int64)
    range_image = np.full((n_scan, horizon_scan), np.inf, dtype=np.float64)
    ranges = np.linalg.norm(points, axis=1)
    for i, (r, c) in enumerate(zip(rings, cols)):
        if r < 0 or r >= n_scan or c < 0 or c >= horizon_scan:
            continue
        if not np.isfinite(ranges[i]):
            continue
        if ranges[i] < range_image[r, c]:
            range_image[r, c] = ranges[i]
            index_image[r, c] = i
    return index_image


def _find_neighbor_index(
    index_image: np.ndarray,
    ring: int,
    col: int,
    col_search_span: int,
    wrap_col: bool = True,
) -> int:
    n_scan, horizon_scan = index_image.shape
    if ring < 0 or ring >= n_scan:
        return -1
    # Try exact column first, then symmetrically expand within the local span.
    offsets = [0]
    for d in range(1, max(0, col_search_span) + 1):
        offsets.extend([-d, d])
    for offset in offsets:
        candidate_col = col + offset
        if wrap_col:
            candidate_col %= horizon_scan
        elif candidate_col < 0 or candidate_col >= horizon_scan:
            continue
        idx = int(index_image[ring, candidate_col])
        if idx >= 0:
            return idx
    return -1


def compute_cancellation_confidence(b_vectors: np.ndarray, eps: float = 1e-6) -> float:
    """Return ||sum b_k|| / (sum ||b_k|| + eps), clipped to [0, 1].

    This is the explicit anti-cancellation confidence used by the ring4 method.
    """
    b_vectors = np.asarray(b_vectors, dtype=np.float64)
    if b_vectors.ndim != 2 or b_vectors.shape[1] != 3 or len(b_vectors) == 0:
        return 0.0
    numerator = float(np.linalg.norm(np.sum(b_vectors, axis=0)))
    denominator = float(np.sum(np.linalg.norm(b_vectors, axis=1))) + eps
    return float(np.clip(numerator / denominator, 0.0, 1.0))


def compute_ring4_structure_field(
    points: np.ndarray,
    rings: np.ndarray,
    n_scan: int,
    horizon_scan: int,
    sensor_origin: np.ndarray | None = None,
    col: np.ndarray | None = None,
    col_angle_mode: str = "xy",
    eps: float = 1e-6,
    eps_g: float = 1e-9,
    min_confidence: float = 0.05,
    min_pairs: int = 4,
    col_search_span: int = 1,
    orient_to_view: bool = True,
) -> StructureField:
    """Compute range-image four-neighborhood virtual structure tensors.

    For point p_i, use up/right/down/left neighbors in ring image, define
    v1..v4, v5=v1, then

        b_k = (v_k x v_{k+1}) / (||v_k|| ||v_{k+1}|| + eps)^2
        a_i = sum_k b_k
        g_i = a_i / ||a_i||
        G_i = g_i g_i^T
        s_i = ||sum_k b_k|| / (sum_k ||b_k|| + eps)

    The confidence s_i is a cancellation guard: when the four b_k vectors cancel,
    g_i is unstable and the point is marked invalid if s_i < min_confidence.
    """
    points = np.asarray(points, dtype=np.float64)
    rings = np.asarray(rings, dtype=np.int32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape [N, 3]")
    if len(points) != len(rings):
        raise ValueError("points and rings must have the same length")
    if not np.isfinite(points).all():
        raise ValueError("points must be finite; call filter_points first")
    if not (0.0 <= min_confidence <= 1.0):
        raise ValueError("min_confidence must be in [0, 1]")
    if min_pairs < 1 or min_pairs > 4:
        raise ValueError("min_pairs must be in [1, 4]")
    if eps <= 0 or eps_g <= 0:
        raise ValueError("eps and eps_g must be positive")

    cols = compute_horizon_col(points, horizon_scan, col_angle_mode) if col is None else np.asarray(col, dtype=np.int32)
    if len(cols) != len(points):
        raise ValueError("col must have the same length as points")

    origin = np.zeros(3, dtype=np.float64) if sensor_origin is None else np.asarray(sensor_origin, dtype=np.float64)
    if origin.shape != (3,):
        raise ValueError("sensor_origin must have shape [3]")

    field = _empty_field(points, rings, cols)
    if len(points) == 0:
        return field

    index_image = build_ring_image_index(points, rings, cols, n_scan, horizon_scan)

    for i, center in enumerate(points):
        r = int(rings[i])
        c = int(cols[i])
        if r <= 0 or r >= n_scan - 1:
            continue

        up_idx = _find_neighbor_index(index_image, r - 1, c, col_search_span)
        right_idx = _find_neighbor_index(index_image, r, c + 1, col_search_span)
        down_idx = _find_neighbor_index(index_image, r + 1, c, col_search_span)
        left_idx = _find_neighbor_index(index_image, r, c - 1, col_search_span)
        neighbor_indices = [up_idx, right_idx, down_idx, left_idx]
        if any(idx < 0 for idx in neighbor_indices):
            continue

        vectors = [points[idx] - center for idx in neighbor_indices]
        vectors.append(vectors[0])

        b_list: list[np.ndarray] = []
        view = origin - center
        view_norm = float(np.linalg.norm(view))
        for k in range(4):
            vk = vectors[k]
            vk1 = vectors[k + 1]
            nk = float(np.linalg.norm(vk))
            nk1 = float(np.linalg.norm(vk1))
            if nk <= eps or nk1 <= eps:
                continue
            cross = np.cross(vk, vk1)
            if not np.isfinite(cross).all():
                continue
            denom = (nk * nk1 + eps) ** 2
            b = cross / denom
            if np.linalg.norm(b) <= eps_g:
                continue
            if orient_to_view and view_norm > eps and np.dot(b, view) < 0.0:
                b = -b
            b_list.append(b)

        if len(b_list) < min_pairs:
            continue

        b_array = np.asarray(b_list, dtype=np.float64)
        a = np.sum(b_array, axis=0)
        a_norm = float(np.linalg.norm(a))
        b_norm_sum = float(np.sum(np.linalg.norm(b_array, axis=1)))
        if a_norm <= eps_g or b_norm_sum <= eps_g:
            continue

        confidence = compute_cancellation_confidence(b_array, eps=eps)
        if confidence < min_confidence:
            continue

        g = a / a_norm
        field.vectors[i] = g
        field.tensors[i] = np.outer(g, g)
        field.confidence[i] = confidence
        field.valid[i] = True

    return field
