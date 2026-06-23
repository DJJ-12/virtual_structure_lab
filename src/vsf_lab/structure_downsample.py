from __future__ import annotations

from collections import defaultdict

import numpy as np

from .structure_vector import StructureField


def _principal_vector_from_tensor(G: np.ndarray) -> np.ndarray:
    G = 0.5 * (G + G.T)
    eigenvalues, eigenvectors = np.linalg.eigh(G)
    g = eigenvectors[:, int(np.argmax(eigenvalues))]
    norm = float(np.linalg.norm(g))
    if norm <= 0 or not np.isfinite(norm):
        return np.zeros(3, dtype=np.float64)
    return g / norm


def _mode_int(values: np.ndarray) -> int:
    """Return a deterministic integer mode for debug metadata."""
    values = np.asarray(values, dtype=np.int64)
    if values.size == 0:
        return -1
    values = values[values >= 0]
    if values.size == 0:
        return -1
    unique, counts = np.unique(values, return_counts=True)
    return int(unique[int(np.argmax(counts))])


def voxel_downsample_structure_field(
    field: StructureField,
    voxel_size: float,
    min_points_per_voxel: int = 1,
    eps: float = 1e-9,
) -> StructureField:
    """Voxel downsample points together with virtual structure tensors.

    Each voxel stores a confidence-weighted average position and tensor:

        p_V = sum_i s_i p_i / sum_i s_i
        G_V = sum_i s_i G_i / sum_i s_i, then symmetrized and trace-normalized
        s_V = mean_i s_i

    Ring/column metadata are not used for later structure computation after
    downsampling, because voxel filtering destroys range-image topology. They
    are nevertheless preserved as representative voxel debug metadata using a
    deterministic mode over the original points in the voxel.

    This function must be used after computing ring-image structures on the
    original filtered scan.
    """
    if voxel_size <= 0:
        raise ValueError("voxel_size must be positive")
    if min_points_per_voxel <= 0:
        raise ValueError("min_points_per_voxel must be positive")

    points = np.asarray(field.points, dtype=np.float64)
    empty = StructureField(
        points=np.zeros((0, 3), dtype=np.float64),
        vectors=np.zeros((0, 3), dtype=np.float64),
        tensors=np.zeros((0, 3, 3), dtype=np.float64),
        confidence=np.zeros(0, dtype=np.float64),
        valid=np.zeros(0, dtype=bool),
        ring=np.zeros(0, dtype=np.int32) if field.ring is not None else None,
        col=np.zeros(0, dtype=np.int32) if field.col is not None else None,
    )
    if len(points) == 0:
        return empty

    valid_indices = np.flatnonzero(field.valid)
    if len(valid_indices) == 0:
        return empty

    voxel_keys = np.floor(points[valid_indices] / voxel_size).astype(np.int64)
    buckets: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for idx, key in zip(valid_indices, voxel_keys):
        buckets[tuple(int(v) for v in key)].append(int(idx))

    out_points: list[np.ndarray] = []
    out_vectors: list[np.ndarray] = []
    out_tensors: list[np.ndarray] = []
    out_conf: list[float] = []
    out_ring: list[int] = []
    out_col: list[int] = []

    for key in sorted(buckets):
        indices = np.asarray(buckets[key], dtype=np.int64)
        if len(indices) < min_points_per_voxel:
            continue
        conf = np.asarray(field.confidence[indices], dtype=np.float64)
        conf = np.clip(conf, 0.0, 1.0)
        weight_sum = float(np.sum(conf))
        if weight_sum <= eps:
            weights = np.full(len(indices), 1.0 / len(indices), dtype=np.float64)
        else:
            weights = conf / weight_sum

        p = np.sum(weights[:, None] * points[indices], axis=0)
        G = np.sum(weights[:, None, None] * field.tensors[indices], axis=0)
        G = 0.5 * (G + G.T)
        tr = float(np.trace(G))
        if tr <= eps or not np.isfinite(tr):
            continue
        G = G / tr
        g = _principal_vector_from_tensor(G)
        if np.linalg.norm(g) <= eps:
            continue
        out_points.append(p)
        out_tensors.append(G)
        out_vectors.append(g)
        out_conf.append(float(np.mean(conf)))
        if field.ring is not None:
            out_ring.append(_mode_int(field.ring[indices]))
        if field.col is not None:
            out_col.append(_mode_int(field.col[indices]))

    n = len(out_points)
    if n == 0:
        return empty

    return StructureField(
        points=np.asarray(out_points, dtype=np.float64),
        vectors=np.asarray(out_vectors, dtype=np.float64),
        tensors=np.asarray(out_tensors, dtype=np.float64),
        confidence=np.asarray(out_conf, dtype=np.float64),
        valid=np.ones(n, dtype=bool),
        ring=np.asarray(out_ring, dtype=np.int32) if field.ring is not None else None,
        col=np.asarray(out_col, dtype=np.int32) if field.col is not None else None,
    )
