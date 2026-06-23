from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def xi_to_rt(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert 6-vector [tx, ty, tz, rx, ry, rz] to R,t.

    Rotation is represented by a rotation vector in radians. This simple global
    parameterization is sufficient for two-frame structure-field experiments.
    """
    xi = np.asarray(xi, dtype=np.float64)
    if xi.shape != (6,):
        raise ValueError("xi must have shape [6]")
    t = xi[:3]
    R = Rotation.from_rotvec(xi[3:6]).as_matrix()
    return R, t


def rt_to_matrix(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    if R.shape != (3, 3) or t.shape != (3,):
        raise ValueError("R must be [3,3] and t must be [3]")
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def matrix_to_xi(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError("T must have shape [4, 4]")
    xi = np.zeros(6, dtype=np.float64)
    xi[:3] = T[:3, 3]
    xi[3:6] = Rotation.from_matrix(T[:3, :3]).as_rotvec()
    return xi
