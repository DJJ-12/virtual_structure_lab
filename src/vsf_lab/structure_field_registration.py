from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .continuous_structure_field import ContinuousStructureTensorField
from .se3_utils import se3_exp
from .structure_vector import StructureField


_SQRT2 = float(np.sqrt(2.0))


def vec_sym_3x3(M: np.ndarray) -> np.ndarray:
    """Return the Frobenius-norm-preserving 6D symmetric vector."""
    M = np.asarray(M, dtype=np.float64)
    return np.array(
        [M[0, 0], M[1, 1], M[2, 2], _SQRT2 * M[0, 1], _SQRT2 * M[0, 2], _SQRT2 * M[1, 2]],
        dtype=np.float64,
    )


def skew(v: np.ndarray) -> np.ndarray:
    """Return the matrix [v]_x satisfying [v]_x u = v cross u."""
    x, y, z = np.asarray(v, dtype=np.float64)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def tensor_rotation_jacobian_sym(A: np.ndarray) -> np.ndarray:
    """Return d vec_sym(Exp(phi^) A Exp(-phi^))/d phi at phi=0."""
    A = 0.5 * (np.asarray(A, dtype=np.float64) + np.asarray(A, dtype=np.float64).T)
    J = np.empty((6, 3), dtype=np.float64)
    for axis in range(3):
        basis = np.zeros(3)
        basis[axis] = 1.0
        K = skew(basis)
        J[:, axis] = vec_sym_3x3(K @ A - A @ K)
    return J


def _sample_source_indices(
    source_field: StructureField,
    max_points: int | None,
    min_source_confidence: float,
) -> np.ndarray:
    indices = np.flatnonzero(
        source_field.valid & (source_field.confidence >= min_source_confidence)
    )
    if max_points is not None and len(indices) > max_points:
        sample_positions = np.linspace(0, len(indices) - 1, max_points, dtype=int)
        indices = indices[sample_positions]
    return indices


def structure_tensor_residuals_and_jacobian(
    xi: np.ndarray,
    source_field: StructureField,
    map_field: ContinuousStructureTensorField,
    T_init: np.ndarray,
    max_points: int | None = 5000,
    min_source_confidence: float = 0.0,
    freeze_weight_jacobian: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Evaluate pure tensor residuals and their analytic left-SE(3) Jacobian.

    ``xi`` is a left perturbation: T=Exp(xi^)@T_init. The active source set and,
    when requested, its confidence/support weights are frozen at T_init. This
    keeps the residual dimension fixed for scipy while invalid current queries
    contribute zero rows and therefore do not contaminate the Hessian.
    """
    T_init = np.asarray(T_init, dtype=np.float64)
    if T_init.shape != (4, 4):
        raise ValueError("T_init must have shape [4,4]")
    indices = _sample_source_indices(source_field, max_points, min_source_confidence)
    if not len(indices):
        raise ValueError("source field has no usable structure points")

    # Freeze the active set at the linearization base to avoid variable residual size.
    R0, t0 = T_init[:3, :3], T_init[:3, 3]
    reference_support = np.zeros(len(indices), dtype=np.float64)
    reference_active = np.zeros(len(indices), dtype=bool)
    for row, point_index in enumerate(indices):
        x0 = R0 @ source_field.points[point_index] + t0
        ok0, _, sm0, _, _ = map_field.query_with_gradient(x0)
        reference_active[row] = ok0
        reference_support[row] = sm0 if ok0 else 0.0
    active_rows = np.flatnonzero(reference_active)
    if not len(active_rows):
        raise ValueError("initial pose has no overlap with the continuous structure field")
    indices = indices[active_rows]
    reference_support = reference_support[active_rows]

    T = se3_exp(np.asarray(xi, dtype=np.float64)) @ T_init
    R, t = T[:3, :3], T[:3, 3]
    residual_blocks = np.zeros((len(indices), 6), dtype=np.float64)
    jacobian_blocks = np.zeros((len(indices), 6, 6), dtype=np.float64)
    valid_count = 0
    support_values: list[float] = []

    for row, point_index in enumerate(indices):
        p = source_field.points[point_index]
        G = source_field.tensors[point_index]
        source_confidence = float(source_field.confidence[point_index])
        x = R @ p + t
        A = R @ G @ R.T
        ok, Gm, sm, Jm, info = map_field.query_with_gradient(x)
        if not ok:
            continue
        valid_count += 1
        support_values.append(sm)
        support_for_weight = reference_support[row] if freeze_weight_jacobian else sm
        weight = max(source_confidence * support_for_weight, 0.0)
        sqrt_weight = float(np.sqrt(weight))
        difference = vec_sym_3x3(A - Gm)
        point_jacobian = np.hstack((np.eye(3), -skew(x)))
        J_difference = np.hstack(
            (-Jm, tensor_rotation_jacobian_sym(A) + Jm @ skew(x))
        )
        residual_blocks[row] = sqrt_weight * difference
        jacobian_blocks[row] = sqrt_weight * J_difference

        if not freeze_weight_jacobian and weight > np.finfo(float).eps:
            dsm_dx = np.asarray(info["support_gradient"], dtype=np.float64)
            dsqrtw_dx = 0.5 * source_confidence / sqrt_weight * dsm_dx
            jacobian_blocks[row] += np.outer(
                difference, dsqrtw_dx @ point_jacobian
            )

    stats = {
        "sampled_source_points": int(len(indices)),
        "valid_residual_points": int(valid_count),
        "invalid_query_points": int(len(indices) - valid_count),
        "invalid_query_ratio": float((len(indices) - valid_count) / len(indices)),
        "mean_support": float(np.mean(support_values)) if support_values else 0.0,
        "transform": T,
    }
    return residual_blocks.reshape(-1), jacobian_blocks.reshape(-1, 6), stats


def structure_tensor_residuals(
    xi: np.ndarray,
    source_field: StructureField,
    map_tensor_field: ContinuousStructureTensorField,
    lambda_support: float | None = None,
    max_points: int | None = 5000,
    min_source_confidence: float = 0.0,
    T_init: np.ndarray | None = None,
) -> np.ndarray:
    """Compatibility wrapper returning only pure structure residuals.

    ``lambda_support`` is accepted for old callers but intentionally ignored:
    constant support penalties are not part of the analytic structure Hessian.
    """
    residual, _, _ = structure_tensor_residuals_and_jacobian(
        xi,
        source_field,
        map_tensor_field,
        np.eye(4) if T_init is None else T_init,
        max_points,
        min_source_confidence,
    )
    return residual


@dataclass
class StructureRegistrationResult:
    transform: np.ndarray
    xi: np.ndarray
    cost: float
    initial_cost: float
    success: bool
    message: str
    nfev: int
    residual_count: int
    jacobian: np.ndarray
    stats: dict


def register_structure_field(
    source_field: StructureField,
    map_tensor_field: ContinuousStructureTensorField,
    initial_transform: np.ndarray | None = None,
    max_points: int | None = 5000,
    min_source_confidence: float = 0.0,
    loss: str = "linear",
    f_scale: float = 0.1,
    max_nfev: int = 50,
    verbose: int = 0,
    freeze_weight_jacobian: bool = True,
) -> StructureRegistrationResult:
    """Optimize a left perturbation using the analytic tensor-field Jacobian."""
    T_init = np.eye(4) if initial_transform is None else np.asarray(initial_transform, dtype=float)

    def evaluate(x: np.ndarray):
        return structure_tensor_residuals_and_jacobian(
            x,
            source_field,
            map_tensor_field,
            T_init,
            max_points,
            min_source_confidence,
            freeze_weight_jacobian,
        )

    residual0, _, _ = evaluate(np.zeros(6))
    result = least_squares(
        lambda x: evaluate(x)[0],
        x0=np.zeros(6),
        jac=lambda x: evaluate(x)[1],
        method="trf",
        loss=loss,
        f_scale=f_scale,
        x_scale=np.array([1.0, 1.0, 1.0, 0.1, 0.1, 0.1]),
        max_nfev=max_nfev,
        verbose=verbose,
    )
    residual, jacobian, stats = evaluate(result.x)
    T = se3_exp(result.x) @ T_init
    return StructureRegistrationResult(
        transform=T,
        xi=np.asarray(result.x),
        cost=float(0.5 * residual @ residual),
        initial_cost=float(0.5 * residual0 @ residual0),
        success=bool(result.success),
        message=str(result.message),
        nfev=int(result.nfev),
        residual_count=int(len(residual)),
        jacobian=jacobian,
        stats=stats,
    )
