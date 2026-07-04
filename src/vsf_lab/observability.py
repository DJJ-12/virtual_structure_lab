from __future__ import annotations

import numpy as np


def analyze_hessian(J: np.ndarray, eps: float = 1e-8) -> dict:
    """Analyze H=J.T@J and its translation/rotation constraint blocks."""
    J = np.asarray(J, dtype=np.float64)
    if J.ndim != 2 or J.shape[1] != 6:
        raise ValueError("J must have shape [M,6]")
    if eps <= 0:
        raise ValueError("eps must be positive")
    H = J.T @ J
    H = 0.5 * (H + H.T)
    eigenvalues = np.maximum(np.linalg.eigvalsh(H), 0.0)
    translation_eigenvalues = np.maximum(np.linalg.eigvalsh(H[:3, :3]), 0.0)
    rotation_eigenvalues = np.maximum(np.linalg.eigvalsh(H[3:, 3:]), 0.0)
    numerical_rank = int(np.sum(eigenvalues > eps))
    condition = float(eigenvalues[-1] / max(float(eigenvalues[0]), eps))
    return {
        "hessian": H,
        "eigenvalues": eigenvalues.tolist(),
        "condition_number": condition,
        "numerical_rank": numerical_rank,
        "min_eigenvalue": float(eigenvalues[0]),
        "max_eigenvalue": float(eigenvalues[-1]),
        "translation_block_eigenvalues": translation_eigenvalues.tolist(),
        "rotation_block_eigenvalues": rotation_eigenvalues.tolist(),
        "degenerate": bool(numerical_rank < 6),
    }

