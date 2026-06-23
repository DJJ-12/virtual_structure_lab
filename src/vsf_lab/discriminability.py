from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .repeatability import transform_points_vectors_tensors
from .structure_vector import StructureField


@dataclass
class DiscriminabilityResult:
    positive_count: int
    negative_count: int
    positive_mean_tensor_distance: float
    negative_mean_tensor_distance: float
    separation_margin: float
    pairwise_probability: float

    def metrics_dict(self) -> dict[str, int | float]:
        return vars(self).copy()


def compute_tensor_discriminability(
    field0: StructureField,
    field1: StructureField,
    T_10: np.ndarray,
    positive_radius: float = 0.5,
    negative_min_radius: float = 2.0,
    sample_count: int = 20000,
    seed: int = 7,
) -> DiscriminabilityResult:
    """Compare tensor distances for matched positive pairs vs random negatives."""
    rng = np.random.default_rng(seed)
    valid0 = np.flatnonzero(field0.valid)
    valid1 = np.flatnonzero(field1.valid)
    _, _, tensors0_in_1 = transform_points_vectors_tensors(
        field0.points, field0.vectors, field0.tensors, T_10
    )
    points0_in_1 = field0.points @ T_10[:3, :3].T + T_10[:3, 3]

    pos_dists = np.empty(0, dtype=np.float64)
    if len(valid0) and len(valid1):
        tree1 = cKDTree(field1.points)
        distances, idx1 = tree1.query(points0_in_1[valid0], k=1)
        accepted = (distances <= positive_radius) & field1.valid[idx1]
        i0 = valid0[accepted]
        i1 = idx1[accepted]
        if len(i0):
            diffs = tensors0_in_1[i0] - field1.tensors[i1]
            pos_dists = np.linalg.norm(diffs, axis=(1, 2))

    neg_dists = np.empty(0, dtype=np.float64)
    if len(valid0) and len(valid1) and sample_count > 0:
        neg_values: list[float] = []
        attempts = 0
        max_attempts = sample_count * 20
        while len(neg_values) < sample_count and attempts < max_attempts:
            attempts += 1
            i0 = int(rng.choice(valid0))
            i1 = int(rng.choice(valid1))
            if np.linalg.norm(points0_in_1[i0] - field1.points[i1]) < negative_min_radius:
                continue
            diff = tensors0_in_1[i0] - field1.tensors[i1]
            neg_values.append(float(np.linalg.norm(diff, ord="fro")))
        neg_dists = np.asarray(neg_values, dtype=np.float64)

    if len(pos_dists) and len(neg_dists):
        # Estimate P(d_positive < d_negative) using paired random samples.
        m = min(len(pos_dists), len(neg_dists), sample_count)
        p = rng.choice(pos_dists, size=m, replace=len(pos_dists) < m)
        n = rng.choice(neg_dists, size=m, replace=len(neg_dists) < m)
        prob = float(np.mean(p < n))
        pos_mean = float(np.mean(pos_dists))
        neg_mean = float(np.mean(neg_dists))
    else:
        prob = float("nan")
        pos_mean = float(np.mean(pos_dists)) if len(pos_dists) else float("nan")
        neg_mean = float(np.mean(neg_dists)) if len(neg_dists) else float("nan")

    return DiscriminabilityResult(
        positive_count=int(len(pos_dists)),
        negative_count=int(len(neg_dists)),
        positive_mean_tensor_distance=pos_mean,
        negative_mean_tensor_distance=neg_mean,
        separation_margin=float(neg_mean - pos_mean) if np.isfinite(pos_mean) and np.isfinite(neg_mean) else float("nan"),
        pairwise_probability=prob,
    )
