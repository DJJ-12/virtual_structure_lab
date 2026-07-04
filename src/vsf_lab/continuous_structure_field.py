from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .structure_vector import StructureField


_SQRT2 = float(np.sqrt(2.0))


def _vec_sym_3x3(M: np.ndarray) -> np.ndarray:
    return np.array(
        [M[0, 0], M[1, 1], M[2, 2], _SQRT2 * M[0, 1], _SQRT2 * M[0, 2], _SQRT2 * M[1, 2]],
        dtype=np.float64,
    )


class ContinuousStructureTensorField:
    """Gaussian-interpolated submap tensor field with analytic spatial gradient."""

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
        if radius <= 0 or sigma <= 0 or eps <= 0:
            raise ValueError("radius, sigma, and eps must be positive")
        finite = (
            np.isfinite(points).all(axis=1)
            & np.isfinite(tensors).all(axis=(1, 2))
            & np.isfinite(confidence)
        )
        self.points = points[finite]
        self.tensors = tensors[finite]
        self.confidence = np.clip(confidence[finite], 0.0, 1.0)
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
            radius,
            sigma,
            eps,
        )

    def query_with_gradient(
        self, x: np.ndarray
    ) -> tuple[bool, np.ndarray, float, np.ndarray, dict]:
        """Query G_M(x), support, and d vec_sym(G_M)/dx.

        The weighted average is not trace-normalized again: trace-one input
        tensors and normalized weights already preserve trace, while an extra
        normalization would invalidate the analytic quotient-rule gradient.
        """
        x = np.asarray(x, dtype=np.float64)
        zero_tensor = np.eye(3, dtype=np.float64) / 3.0
        zero_gradient = np.zeros((6, 3), dtype=np.float64)
        if x.shape != (3,) or not np.isfinite(x).all():
            return False, zero_tensor, 0.0, zero_gradient, {"reason": "nonfinite_query"}
        if self.tree is None:
            return False, zero_tensor, 0.0, zero_gradient, {"reason": "empty_field"}
        indices = self.tree.query_ball_point(x, self.radius)
        if not indices:
            return False, zero_tensor, 0.0, zero_gradient, {"reason": "empty_neighborhood"}
        indices = np.asarray(indices, dtype=np.int64)
        delta = x[None, :] - self.points[indices]
        dist2 = np.einsum("ij,ij->i", delta, delta)
        alpha = self.confidence[indices] * np.exp(
            -dist2 / (2.0 * self.sigma * self.sigma)
        )
        beta = float(np.sum(alpha))
        if beta <= self.eps or not np.isfinite(beta):
            return False, zero_tensor, 0.0, zero_gradient, {
                "reason": "insufficient_weight",
                "neighbor_count": int(len(indices)),
                "beta": beta,
            }

        Gm = np.einsum("n,nij->ij", alpha, self.tensors[indices]) / beta
        Gm = 0.5 * (Gm + Gm.T)
        d_alpha_dx = -alpha[:, None] * delta / (self.sigma * self.sigma)
        Jm = np.empty((6, 3), dtype=np.float64)
        dG = np.empty((3, 3, 3), dtype=np.float64)
        centered_tensors = self.tensors[indices] - Gm[None, :, :]
        for axis in range(3):
            derivative = np.einsum(
                "n,nij->ij", d_alpha_dx[:, axis], centered_tensors
            ) / beta
            derivative = 0.5 * (derivative + derivative.T)
            dG[axis] = derivative
            Jm[:, axis] = _vec_sym_3x3(derivative)

        support = beta / (beta + self.eps)
        d_beta_dx = np.sum(d_alpha_dx, axis=0)
        support_gradient = self.eps * d_beta_dx / (beta + self.eps) ** 2
        info = {
            "reason": "ok",
            "neighbor_count": int(len(indices)),
            "beta": beta,
            "dG_dx": dG,
            "support_gradient": support_gradient,
        }
        return True, Gm, float(np.clip(support, 0.0, 1.0)), Jm, info

    def query(self, x: np.ndarray) -> tuple[np.ndarray, float, bool]:
        """Backward-compatible tensor/support query without exposing gradient."""
        ok, Gm, support, _, _ = self.query_with_gradient(x)
        return Gm, support, ok

