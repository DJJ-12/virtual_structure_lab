#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vsf_lab.experiment_utils import print_frame_statistics  # noqa: E402
from vsf_lab.rosbag_reader import read_pointcloud_frames_from_bag  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Export selected PointCloud2 frames to NPZ")
    parser.add_argument("--bag", required=True)
    parser.add_argument("--topic", default="/cx/cloud")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--output", default="results/cx16_frames.npz")
    args = parser.parse_args()
    if args.count <= 0:
        raise ValueError("--count must be positive")

    indices = list(range(args.start, args.start + args.count))
    frames = read_pointcloud_frames_from_bag(args.bag, args.topic, indices)
    arrays: dict[str, np.ndarray] = {}
    for local_index, frame in enumerate(frames):
        print_frame_statistics(frame, args.topic, f"FRAME{indices[local_index]}")
        suffix = f"{local_index:03d}"
        arrays[f"points_{suffix}"] = frame.points
        arrays[f"intensity_{suffix}"] = frame.intensity
        arrays[f"ring_{suffix}"] = frame.ring
        arrays[f"time_{suffix}"] = frame.time
        arrays[f"stamp_{suffix}"] = np.array(frame.stamp)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    print(f"[EXPORT] saved {len(frames)} frames to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

