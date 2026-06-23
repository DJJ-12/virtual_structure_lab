from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

import numpy as np


@dataclass
class PointCloudFrame:
    stamp: float
    frame_id: str
    points: np.ndarray
    intensity: np.ndarray
    ring: np.ndarray
    time: np.ndarray


def _require_ros2():
    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
    except ImportError as exc:
        raise RuntimeError(
            "ROS2 Python packages are required to read a bag. Source your ROS2 "
            "environment (rclpy, rosbag2_py, sensor_msgs_py)."
        ) from exc
    return rosbag2_py, deserialize_message


def _open_sequential_reader(bag_path: str):
    rosbag2_py, _ = _require_ros2()
    path = Path(bag_path)
    if not path.exists():
        raise FileNotFoundError(f"Bag path does not exist: {bag_path}")

    storage_id = "mcap" if path.suffix.lower() == ".mcap" else "sqlite3"
    metadata_path = path / "metadata.yaml" if path.is_dir() else None
    if metadata_path is not None and metadata_path.exists():
        metadata = metadata_path.read_text(encoding="utf-8", errors="ignore")
        match = re.search(r"storage_identifier:\s*['\"]?([^\s'\"]+)", metadata)
        if match:
            storage_id = match.group(1)
    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(uri=str(path), storage_id=storage_id)
    converter_options = rosbag2_py.ConverterOptions("", "")
    try:
        reader.open(storage_options, converter_options)
    except Exception:
        # Some ROS2 versions auto-detect storage only when storage_id is empty.
        reader = rosbag2_py.SequentialReader()
        storage_options = rosbag2_py.StorageOptions(uri=str(path), storage_id="")
        reader.open(storage_options, converter_options)
    return reader


def _message_stamp_seconds(msg, bag_stamp_ns: int) -> float:
    try:
        sec = int(msg.header.stamp.sec)
        nanosec = int(msg.header.stamp.nanosec)
        if sec != 0 or nanosec != 0:
            return sec + nanosec * 1e-9
    except AttributeError:
        pass
    return float(bag_stamp_ns) * 1e-9


def _as_columns(records: Iterable, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    if isinstance(records, np.ndarray) and records.dtype.names:
        return {name: np.asarray(records[name]).reshape(-1) for name in names}
    rows = list(records)
    if not rows:
        return {name: np.empty(0) for name in names}
    array = np.asarray(rows)
    if array.dtype.names:
        return {name: np.asarray(array[name]).reshape(-1) for name in names}
    return {name: array[:, i] for i, name in enumerate(names)}


def _pointcloud2_to_frame(msg, bag_stamp_ns: int) -> PointCloudFrame:
    try:
        from sensor_msgs_py import point_cloud2
    except ImportError as exc:
        raise RuntimeError("sensor_msgs_py is required to decode PointCloud2") from exc

    names = ("x", "y", "z", "intensity", "ring", "time")
    available = {field.name for field in msg.fields}
    missing = set(names) - available
    if missing:
        raise ValueError(f"PointCloud2 is missing fields: {sorted(missing)}")
    records = point_cloud2.read_points(msg, field_names=names, skip_nans=False)
    columns = _as_columns(records, names)
    points = np.column_stack((columns["x"], columns["y"], columns["z"])).astype(
        np.float64, copy=False
    )
    return PointCloudFrame(
        stamp=_message_stamp_seconds(msg, bag_stamp_ns),
        frame_id=str(msg.header.frame_id),
        points=points,
        intensity=np.asarray(columns["intensity"], dtype=np.float64),
        ring=np.asarray(columns["ring"], dtype=np.int32),
        time=np.asarray(columns["time"], dtype=np.float64),
    )


def read_pointcloud_frames_from_bag(
    bag_path: str,
    topic: str,
    frame_indices: list[int],
) -> list[PointCloudFrame]:
    """Read selected zero-based PointCloud2 messages from one ROS2 bag topic."""
    if not frame_indices:
        return []
    if any(index < 0 for index in frame_indices):
        raise ValueError("frame_indices must be non-negative")

    _, deserialize_message = _require_ros2()
    try:
        from sensor_msgs.msg import PointCloud2
    except ImportError as exc:
        raise RuntimeError("sensor_msgs is required to decode PointCloud2") from exc

    reader = _open_sequential_reader(bag_path)
    requested = set(frame_indices)
    found: dict[int, PointCloudFrame] = {}
    current_index = 0
    last_needed = max(requested)
    while reader.has_next():
        message_topic, serialized, bag_stamp_ns = reader.read_next()
        if message_topic != topic:
            continue
        if current_index in requested:
            msg = deserialize_message(serialized, PointCloud2)
            found[current_index] = _pointcloud2_to_frame(msg, bag_stamp_ns)
        if current_index >= last_needed and len(found) == len(requested):
            break
        current_index += 1

    missing = sorted(requested - found.keys())
    if missing:
        raise IndexError(f"Point cloud frames not found on {topic}: {missing}")
    return [found[index] for index in frame_indices]
