from __future__ import annotations

import numpy as np

from .repeatability import MatchResult


def _score_colors(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores)
    colors = np.empty((len(scores), 3), dtype=float)
    colors[scores >= 0.95] = (0.1, 0.9, 0.1)
    middle = (scores >= 0.85) & (scores < 0.95)
    colors[middle] = (1.0, 0.85, 0.0)
    colors[scores < 0.85] = (0.95, 0.1, 0.1)
    return colors


def visualize_two_frame_repeatability(
    frame0_points_in_1: np.ndarray,
    frame1_points: np.ndarray,
    field0_vectors_in_1: np.ndarray,
    field1_vectors: np.ndarray,
    matches: MatchResult,
    max_arrows: int = 2000,
    arrow_scale: float = 0.5,
) -> None:
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError("Open3D is required for interactive visualization") from exc

    cloud1 = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(frame1_points))
    cloud1.paint_uniform_color((0.55, 0.55, 0.55))
    cloud0 = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(frame0_points_in_1))
    cloud0.paint_uniform_color((0.15, 0.35, 1.0))
    geometries = [cloud1, cloud0]

    count = min(max_arrows, len(matches.point0_indices))
    if count > 0:
        selection = np.linspace(0, len(matches.point0_indices) - 1, count, dtype=int)
        source_indices = matches.point0_indices[selection]
        starts = frame0_points_in_1[source_indices]
        ends = starts + arrow_scale * field0_vectors_in_1[source_indices]
        arrow_points = np.vstack((starts, ends))
        arrow_lines = np.column_stack((np.arange(count), np.arange(count) + count))
        arrows = o3d.geometry.LineSet(
            o3d.utility.Vector3dVector(arrow_points),
            o3d.utility.Vector2iVector(arrow_lines),
        )
        arrows.colors = o3d.utility.Vector3dVector(_score_colors(matches.scores[selection]))
        geometries.append(arrows)

        # Reuse the same bounded selection for correspondence lines.
        targets = frame1_points[matches.point1_indices[selection]]
        match_points = np.vstack((starts, targets))
        match_lines = np.column_stack((np.arange(count), np.arange(count) + count))
        correspondence = o3d.geometry.LineSet(
            o3d.utility.Vector3dVector(match_points),
            o3d.utility.Vector2iVector(match_lines),
        )
        correspondence.colors = o3d.utility.Vector3dVector(
            _score_colors(matches.scores[selection])
        )
        geometries.append(correspondence)

    o3d.visualization.draw_geometries(
        geometries,
        window_name="Virtual structure repeatability",
    )

