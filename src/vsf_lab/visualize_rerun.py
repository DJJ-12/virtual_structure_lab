from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def _colors_from_scores(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores)
    colors = np.full((len(scores), 3), (140, 140, 140), dtype=np.uint8)
    colors[scores >= 0.95] = (25, 230, 25)
    middle = (scores >= 0.85) & (scores < 0.95)
    colors[middle] = (255, 215, 0)
    colors[scores < 0.85] = (240, 25, 25)
    return colors


def log_sequence_to_rerun(
    frames: Iterable[dict],
    application_id: str = "virtual_structure_lab",
    spawn: bool = True,
) -> bool:
    """Log dictionaries with points/vectors/valid/scores to a Rerun timeline."""
    try:
        import rerun as rr
    except ImportError:
        print("Rerun is not installed. Skip rerun visualization.")
        return False

    try:
        try:
            rr.init(application_id, spawn=spawn)
        except TypeError:
            rr.init(application_id)
            if spawn and hasattr(rr, "spawn"):
                rr.spawn()
        for fallback_index, frame in enumerate(frames):
            frame_index = int(frame.get("frame_index", fallback_index))
            if hasattr(rr, "set_time"):
                rr.set_time("frame", sequence=frame_index)
            else:
                rr.set_time_sequence("frame", frame_index)

            points = np.asarray(frame["points"], dtype=float)
            scores = np.asarray(frame.get("scores", np.full(len(points), np.nan)))
            colors = np.full((len(points), 3), (150, 150, 150), dtype=np.uint8)
            scored = np.isfinite(scores)
            colors[scored] = _colors_from_scores(scores[scored])
            rr.log("world/points", rr.Points3D(points, colors=colors, radii=0.025))

            vectors = np.asarray(frame.get("vectors", np.empty((0, 3))), dtype=float)
            valid = np.asarray(frame.get("valid", np.ones(len(vectors), dtype=bool)))
            if len(vectors) == len(points) and np.any(valid):
                arrow_colors = colors[valid]
                rr.log(
                    "world/structure_vectors",
                    rr.Arrows3D(
                        origins=points[valid],
                        vectors=0.5 * vectors[valid],
                        colors=arrow_colors,
                    ),
                )
        return True
    except Exception as exc:
        print(f"Rerun visualization failed and was skipped: {exc}")
        return False

