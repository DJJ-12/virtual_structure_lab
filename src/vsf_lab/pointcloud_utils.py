from __future__ import annotations

import numpy as np

from .rosbag_reader import PointCloudFrame


def _select(frame: PointCloudFrame, indices: np.ndarray) -> PointCloudFrame:
    return PointCloudFrame(
        stamp=frame.stamp,
        frame_id=frame.frame_id,
        points=frame.points[indices],
        intensity=frame.intensity[indices],
        ring=frame.ring[indices],
        time=frame.time[indices],
    )


def filter_points(
    frame: PointCloudFrame,
    min_range: float = 1.0,
    max_range: float = 80.0,
    z_min: float | None = None,
    z_max: float | None = None,
) -> PointCloudFrame:
    if min_range < 0 or max_range <= min_range:
        raise ValueError("Expected 0 <= min_range < max_range")
    if any(len(values) != len(frame.points) for values in (frame.intensity, frame.ring, frame.time)):
        raise ValueError("Point attributes must have the same length as points")
    finite = np.isfinite(frame.points).all(axis=1)
    ranges = np.linalg.norm(frame.points, axis=1)
    mask = finite & (ranges >= min_range) & (ranges <= max_range)
    if z_min is not None:
        mask &= frame.points[:, 2] >= z_min
    if z_max is not None:
        mask &= frame.points[:, 2] <= z_max
    return _select(frame, np.flatnonzero(mask))


def voxel_downsample_frame(frame: PointCloudFrame, voxel_size: float) -> PointCloudFrame:
    """Deterministically keep one representative point (and its fields) per voxel."""
    if voxel_size <= 0:
        raise ValueError("voxel_size must be positive")
    if len(frame.points) == 0:
        return _select(frame, np.empty(0, dtype=int))
    voxel_keys = np.floor(frame.points / voxel_size).astype(np.int64)
    _, first_indices = np.unique(voxel_keys, axis=0, return_index=True)
    return _select(frame, np.sort(first_indices))

