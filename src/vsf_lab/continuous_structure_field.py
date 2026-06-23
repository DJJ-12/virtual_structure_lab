from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .structure_vector import StructureField


class ContinuousStructureTensorField:
    """Gaussian-interpolated continuous virtual structure tensor field.

    The discrete map consists of downsampled points (q_j, G_j, s_j). Querying at
    x returns G_M(x), the confidence-weighted local interpolation of nearby
    tensors, plus a support confidence s_M(x).
    """

    def __init__(
        self,
        points: np.ndarray,
        tensors: np.ndarray,
        confidence: np.ndarray,
        radius: float,
        sigma: float,
        eps: float = 1e-9,
    ) -> None:
        points = np.asarray(points, dtype=np.float64)
        tensors = np.asarray(tensors, dtype=np.float64)
        confidence = np.asarray(confidence, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points must have shape [N, 3]")
        if tensors.shape != (len(points), 3, 3):
            raise ValueError("tensors must have shape [N, 3, 3]")
        if confidence.shape != (len(points),):
            raise ValueError("confidence must have shape [N]")
        if radius <= 0 or sigma <= 0:
            raise ValueError("radius and sigma must be positive")
        self.points = points
        self.tensors = tensors
        self.confidence = np.clip(confidence, 0.0, 1.0)
        self.radius = float(radius)
        self.sigma = float(sigma)
        self.eps = float(eps)
        self.tree = cKDTree(self.points) if len(self.points) else None

    @classmethod
    def from_structure_field(
        cls,
        field: StructureField,
        radius: float,
        sigma: float,
        eps: float = 1e-9,
    ) -> "ContinuousStructureTensorField":
        valid = np.flatnonzero(field.valid)
        return cls(
            field.points[valid],
            field.tensors[valid],
            field.confidence[valid],
            radius=radius,
            sigma=sigma,
            eps=eps,
        )

    def query(self, x: np.ndarray) -> tuple[np.ndarray, float, bool]:
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (3,):
            raise ValueError("x must have shape [3]")
        if self.tree is None or len(self.points) == 0:
            return np.eye(3, dtype=np.float64) / 3.0, 0.0, False

        idx = self.tree.query_ball_point(x, self.radius)
        if len(idx) == 0:
            return np.eye(3, dtype=np.float64) / 3.0, 0.0, False
        idx = np.asarray(idx, dtype=np.int64)
        diff = self.points[idx] - x
        dist2 = np.einsum("ij,ij->i", diff, diff)
        alpha = self.confidence[idx] * np.exp(-dist2 / (2.0 * self.sigma * self.sigma))
        alpha_sum = float(np.sum(alpha))
        if alpha_sum <= self.eps or not np.isfinite(alpha_sum):
            return np.eye(3, dtype=np.float64) / 3.0, 0.0, False

        G = np.einsum("i,ijk->jk", alpha, self.tensors[idx]) / (alpha_sum + self.eps)
        G = 0.5 * (G + G.T)
        tr = float(np.trace(G))
        if tr <= self.eps or not np.isfinite(tr):
            return np.eye(3, dtype=np.float64) / 3.0, 0.0, False
        G = G / tr

        # Support confidence: high if enough confident nearby tensors contribute.
        # This is intentionally bounded in [0, 1].
        sM = alpha_sum / (alpha_sum + self.eps)
        return G, float(np.clip(sM, 0.0, 1.0)), True
