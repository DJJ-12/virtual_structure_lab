from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .continuous_structure_field import ContinuousStructureTensorField
from .structure_downsample import voxel_downsample_structure_field
from .structure_vector import StructureField


def transform_structure_field(field: StructureField, T_map_lidar: np.ndarray) -> StructureField:
    """Transform points, dominant vectors, and tensors from lidar to map frame."""
    T = np.asarray(T_map_lidar, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError("T_map_lidar must have shape [4,4]")
    R, t = T[:3, :3], T[:3, 3]
    points = field.points @ R.T + t
    vectors = field.vectors @ R.T
    tensors = np.einsum("ab,nbc,dc->nad", R, field.tensors, R)
    return StructureField(
        points=points,
        vectors=vectors,
        tensors=tensors,
        confidence=field.confidence.copy(),
        valid=field.valid.copy(),
    )


@dataclass
class StructureKeyframe:
    frame_idx: int
    stamp: float
    T_map_lidar: np.ndarray
    field_lidar: StructureField
    field_map: StructureField


class StructureSubmap:
    """Sliding collection of map-frame structure keyframes."""

    def __init__(self, max_keyframes: int = 10, voxel: float = 0.15) -> None:
        if max_keyframes <= 0 or voxel <= 0:
            raise ValueError("max_keyframes and voxel must be positive")
        self.max_keyframes = int(max_keyframes)
        self.voxel = float(voxel)
        self.keyframes: deque[StructureKeyframe] = deque()
        self._merged_field: StructureField | None = None

    def add_keyframe(self, keyframe: StructureKeyframe) -> None:
        """Append a keyframe and evict the oldest outside the active window."""
        self.keyframes.append(keyframe)
        while len(self.keyframes) > self.max_keyframes:
            self.keyframes.popleft()
        self._merged_field = None

    def merged_structure_field(self) -> StructureField:
        """Merge active map-frame tensors and voxel-filter them once more."""
        if self._merged_field is not None:
            return self._merged_field
        if not self.keyframes:
            raise ValueError("cannot build a field from an empty submap")
        points = np.concatenate([keyframe.field_map.points for keyframe in self.keyframes])
        vectors = np.concatenate([keyframe.field_map.vectors for keyframe in self.keyframes])
        tensors = np.concatenate([keyframe.field_map.tensors for keyframe in self.keyframes])
        confidence = np.concatenate([keyframe.field_map.confidence for keyframe in self.keyframes])
        valid = np.concatenate([keyframe.field_map.valid for keyframe in self.keyframes])
        merged = StructureField(points, vectors, tensors, confidence, valid)
        self._merged_field = voxel_downsample_structure_field(merged, self.voxel)
        return self._merged_field

    def build_continuous_field(
        self, radius: float, sigma: float
    ) -> ContinuousStructureTensorField:
        """Return the continuous tensor field of the active sliding submap."""
        return ContinuousStructureTensorField.from_structure_field(
            self.merged_structure_field(), radius, sigma
        )

