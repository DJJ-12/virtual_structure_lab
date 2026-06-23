from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .continuous_structure_field import ContinuousStructureTensorField
from .se3_utils import matrix_to_xi, rt_to_matrix, xi_to_rt
from .structure_vector import StructureField


def vec_sym_3x3(M: np.ndarray) -> np.ndarray:
    """Vectorize a symmetric 3x3 matrix preserving Frobenius norm."""
    M = np.asarray(M, dtype=np.float64)
    return np.array(
        [
            M[0, 0],
            M[1, 1],
            M[2, 2],
            np.sqrt(2.0) * M[0, 1],
            np.sqrt(2.0) * M[0, 2],
            np.sqrt(2.0) * M[1, 2],
        ],
        dtype=np.float64,
    )


def structure_tensor_residuals(
    xi: np.ndarray,
    source_field: StructureField,
    map_tensor_field: ContinuousStructureTensorField,
    lambda_support: float = 0.05,
    max_points: int | None = 5000,
    min_source_confidence: float = 0.0,
    eps: float = 1e-9,
) -> np.ndarray:
    """Pure structure-field residuals.

    Residual for a source structure point i:

        r_i = vec_sym(R G_i R^T - G_M(R p_i + t))

    weighted by sqrt(s_i * s_M). This function does not use point-to-plane,
    point-to-point ICP, NDT, corner/surface, or any conventional geometric
    distance residual. Optional support residual only penalizes queries without
    nearby map structure-field support.
    """
    if lambda_support < 0:
        raise ValueError("lambda_support must be non-negative")
    R, t = xi_to_rt(xi)
    valid_indices = np.flatnonzero(source_field.valid & (source_field.confidence >= min_source_confidence))
    if max_points is not None and len(valid_indices) > max_points:
        step = max(1, int(np.floor(len(valid_indices) / max_points)))
        valid_indices = valid_indices[::step][:max_points]

    residuals: list[float] = []
    support_scale = float(np.sqrt(lambda_support))
    zero_tensor_residual = np.zeros(6, dtype=np.float64)

    for i in valid_indices:
        p = source_field.points[i]
        G = source_field.tensors[i]
        s = float(source_field.confidence[i])
        x = R @ p + t
        Gm = R @ G @ R.T
        GM, sM, ok = map_tensor_field.query(x)

        # IMPORTANT: scipy.optimize.least_squares requires the residual vector
        # length to stay constant for every xi. Therefore every selected source
        # point must always contribute the same 7 residuals:
        #   6 tensor residual components + 1 support residual.
        # If the query has no map support, the tensor residual is set to zero
        # and only the support residual is active. This keeps the objective pure
        # structure-field based while avoiding dimension changes during optimization.
        if not ok:
            residuals.extend(zero_tensor_residual.tolist())
            residuals.append(support_scale if lambda_support > 0 else 0.0)
            continue

        diff = Gm - GM
        w = float(np.sqrt(max(s * sM, eps)))
        residuals.extend((w * vec_sym_3x3(diff)).tolist())
        residuals.append(support_scale * (1.0 - sM) if lambda_support > 0 else 0.0)

    if not residuals:
        # Keep scipy least_squares from seeing a zero-length residual vector.
        return np.zeros(7, dtype=np.float64)
    return np.asarray(residuals, dtype=np.float64)


@dataclass
class StructureRegistrationResult:
    transform: np.ndarray
    xi: np.ndarray
    cost: float
    success: bool
    message: str
    nfev: int
    residual_count: int


def register_structure_field(
    source_field: StructureField,
    map_tensor_field: ContinuousStructureTensorField,
    initial_transform: np.ndarray | None = None,
    lambda_support: float = 0.05,
    max_points: int | None = 5000,
    min_source_confidence: float = 0.0,
    loss: str = "huber",
    f_scale: float = 0.1,
    max_nfev: int = 50,
    verbose: int = 0,
) -> StructureRegistrationResult:
    xi0 = np.zeros(6, dtype=np.float64) if initial_transform is None else matrix_to_xi(initial_transform)
    result = least_squares(
        structure_tensor_residuals,
        x0=xi0,
        args=(source_field, map_tensor_field, lambda_support, max_points, min_source_confidence),
        loss=loss,
        f_scale=f_scale,
        max_nfev=max_nfev,
        verbose=verbose,
    )
    R, t = xi_to_rt(result.x)
    T = rt_to_matrix(R, t)
    residual = structure_tensor_residuals(
        result.x,
        source_field,
        map_tensor_field,
        lambda_support=lambda_support,
        max_points=max_points,
        min_source_confidence=min_source_confidence,
    )
    return StructureRegistrationResult(
        transform=T,
        xi=result.x,
        cost=float(result.cost),
        success=bool(result.success),
        message=str(result.message),
        nfev=int(result.nfev),
        residual_count=int(len(residual)),
    )
