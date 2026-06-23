from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .structure_vector import StructureField


@dataclass
class MatchResult:
    point0_indices: np.ndarray
    point1_indices: np.ndarray
    distances: np.ndarray
    scores: np.ndarray
    angles_deg: np.ndarray
    confidence0: np.ndarray
    confidence1: np.ndarray
    tensor_distances: np.ndarray
    tensor_scores: np.ndarray
    confidence_product: np.ndarray


@dataclass
class RepeatabilityResult:
    matched_count: int
    matched_ratio: float
    mean_score: float
    median_score: float
    mean_angle_deg: float
    median_angle_deg: float
    p90_angle_deg: float
    ratio_angle_lt_5deg: float
    ratio_angle_lt_10deg: float
    ratio_angle_lt_15deg: float
    ratio_angle_lt_30deg: float
    mean_tensor_distance: float
    median_tensor_distance: float
    p90_tensor_distance: float
    mean_tensor_score: float
    median_tensor_score: float
    ratio_tensor_score_gt_0_7: float
    ratio_tensor_score_gt_0_8: float
    ratio_tensor_score_gt_0_9: float
    matches: MatchResult

    def metrics_dict(self) -> dict[str, int | float]:
        return {key: value for key, value in vars(self).items() if key != "matches"}


def estimate_relative_transform_icp(
    source_points: np.ndarray,
    target_points: np.ndarray,
    voxel_size: float = 0.3,
    max_correspondence_distance: float = 1.0,
    initial_transform: np.ndarray | None = None,
    return_diagnostics: bool = False,
):
    """Estimate T_target_source with Open3D point-to-point ICP."""
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError("Open3D is required for ICP alignment") from exc

    source_points = np.asarray(source_points, dtype=np.float64)
    target_points = np.asarray(target_points, dtype=np.float64)
    if len(source_points) == 0 or len(target_points) == 0:
        raise ValueError("ICP requires two non-empty point clouds")
    source = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(source_points))
    target = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(target_points))
    if voxel_size > 0:
        source = source.voxel_down_sample(voxel_size)
        target = target.voxel_down_sample(voxel_size)
    init = np.eye(4) if initial_transform is None else np.asarray(initial_transform, dtype=float)
    if init.shape != (4, 4):
        raise ValueError("initial_transform must have shape [4, 4]")
    result = o3d.pipelines.registration.registration_icp(
        source,
        target,
        max_correspondence_distance,
        init,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100),
    )
    transform = np.asarray(result.transformation)
    if return_diagnostics:
        return transform, float(result.fitness), float(result.inlier_rmse)
    return transform


def transform_points_and_vectors(
    points: np.ndarray, vectors: np.ndarray, transform: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    transform = np.asarray(transform, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError("transform must have shape [4, 4]")
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    return points @ rotation.T + translation, vectors @ rotation.T


def transform_points_vectors_tensors(
    points: np.ndarray,
    vectors: np.ndarray,
    tensors: np.ndarray,
    transform: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    transform = np.asarray(transform, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError("transform must have shape [4, 4]")
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    points_t = points @ rotation.T + translation
    vectors_t = vectors @ rotation.T
    tensors_t = np.empty_like(tensors, dtype=np.float64)
    for i in range(len(tensors)):
        tensors_t[i] = rotation @ tensors[i] @ rotation.T
    return points_t, vectors_t, tensors_t


def _empty_matches() -> MatchResult:
    empty_i = np.empty(0, dtype=np.int64)
    empty_f = np.empty(0, dtype=np.float64)
    return MatchResult(
        point0_indices=empty_i,
        point1_indices=empty_i,
        distances=empty_f,
        scores=empty_f,
        angles_deg=empty_f,
        confidence0=empty_f,
        confidence1=empty_f,
        tensor_distances=empty_f,
        tensor_scores=empty_f,
        confidence_product=empty_f,
    )


def compute_repeatability(
    field0: StructureField,
    field1: StructureField,
    T_10: np.ndarray,
    match_radius: float = 0.5,
) -> RepeatabilityResult:
    if match_radius <= 0:
        raise ValueError("match_radius must be positive")
    valid0_indices = np.flatnonzero(field0.valid)
    valid0_count = len(valid0_indices)
    matches = _empty_matches()

    if valid0_count and len(field1.points):
        points0_in_1, vectors0_in_1, tensors0_in_1 = transform_points_vectors_tensors(
            field0.points, field0.vectors, field0.tensors, T_10
        )
        distances, indices1 = cKDTree(field1.points).query(points0_in_1[valid0_indices], k=1)
        accepted = (distances <= match_radius) & field1.valid[indices1]
        indices0 = valid0_indices[accepted]
        indices1 = np.asarray(indices1[accepted], dtype=np.int64)
        distances = np.asarray(distances[accepted], dtype=np.float64)
        if len(indices0):
            dots = np.einsum("ij,ij->i", vectors0_in_1[indices0], field1.vectors[indices1])
            scores = np.clip(np.abs(dots), 0.0, 1.0)
            angles = np.degrees(np.arccos(scores))
            tensor_diffs = tensors0_in_1[indices0] - field1.tensors[indices1]
            tensor_distances = np.linalg.norm(tensor_diffs, axis=(1, 2))
            tensor_scores = np.clip(1.0 - tensor_distances / np.sqrt(2.0), 0.0, 1.0)
            c0 = field0.confidence[indices0]
            c1 = field1.confidence[indices1]
            matches = MatchResult(
                point0_indices=indices0,
                point1_indices=indices1,
                distances=distances,
                scores=scores,
                angles_deg=angles,
                confidence0=c0,
                confidence1=c1,
                tensor_distances=tensor_distances,
                tensor_scores=tensor_scores,
                confidence_product=c0 * c1,
            )

    count = len(matches.scores)
    if count:
        mean_score = float(np.mean(matches.scores))
        median_score = float(np.median(matches.scores))
        mean_angle = float(np.mean(matches.angles_deg))
        median_angle = float(np.median(matches.angles_deg))
        p90_angle = float(np.percentile(matches.angles_deg, 90))
        ratios = {threshold: float(np.mean(matches.angles_deg < threshold)) for threshold in (5, 10, 15, 30)}
        mean_tensor_distance = float(np.mean(matches.tensor_distances))
        median_tensor_distance = float(np.median(matches.tensor_distances))
        p90_tensor_distance = float(np.percentile(matches.tensor_distances, 90))
        mean_tensor_score = float(np.mean(matches.tensor_scores))
        median_tensor_score = float(np.median(matches.tensor_scores))
        tensor_ratios = {
            threshold: float(np.mean(matches.tensor_scores > threshold))
            for threshold in (0.7, 0.8, 0.9)
        }
    else:
        mean_score = median_score = mean_angle = median_angle = p90_angle = float("nan")
        ratios = {threshold: 0.0 for threshold in (5, 10, 15, 30)}
        mean_tensor_distance = median_tensor_distance = p90_tensor_distance = float("nan")
        mean_tensor_score = median_tensor_score = float("nan")
        tensor_ratios = {threshold: 0.0 for threshold in (0.7, 0.8, 0.9)}

    return RepeatabilityResult(
        matched_count=count,
        matched_ratio=float(count / valid0_count) if valid0_count else 0.0,
        mean_score=mean_score,
        median_score=median_score,
        mean_angle_deg=mean_angle,
        median_angle_deg=median_angle,
        p90_angle_deg=p90_angle,
        ratio_angle_lt_5deg=ratios[5],
        ratio_angle_lt_10deg=ratios[10],
        ratio_angle_lt_15deg=ratios[15],
        ratio_angle_lt_30deg=ratios[30],
        mean_tensor_distance=mean_tensor_distance,
        median_tensor_distance=median_tensor_distance,
        p90_tensor_distance=p90_tensor_distance,
        mean_tensor_score=mean_tensor_score,
        median_tensor_score=median_tensor_score,
        ratio_tensor_score_gt_0_7=tensor_ratios[0.7],
        ratio_tensor_score_gt_0_8=tensor_ratios[0.8],
        ratio_tensor_score_gt_0_9=tensor_ratios[0.9],
        matches=matches,
    )
