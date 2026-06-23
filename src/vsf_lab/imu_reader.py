from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .rosbag_reader import _message_stamp_seconds, _open_sequential_reader, _require_ros2


@dataclass
class ImuSample:
    stamp: float
    frame_id: str
    orientation_xyzw: np.ndarray
    angular_velocity: np.ndarray
    linear_acceleration: np.ndarray


def read_imu_samples_from_bag(
    bag_path: str,
    topic: str,
    t_min: float | None = None,
    t_max: float | None = None,
) -> list[ImuSample]:
    if t_min is not None and t_max is not None and t_max < t_min:
        raise ValueError("t_max must be >= t_min")
    _, deserialize_message = _require_ros2()
    try:
        from sensor_msgs.msg import Imu
    except ImportError as exc:
        raise RuntimeError("sensor_msgs is required to decode IMU messages") from exc

    reader = _open_sequential_reader(bag_path)
    samples: list[ImuSample] = []
    while reader.has_next():
        message_topic, serialized, bag_stamp_ns = reader.read_next()
        if message_topic != topic:
            continue
        msg = deserialize_message(serialized, Imu)
        stamp = _message_stamp_seconds(msg, bag_stamp_ns)
        if t_min is not None and stamp < t_min:
            continue
        if t_max is not None and stamp > t_max:
            continue
        samples.append(
            ImuSample(
                stamp=stamp,
                frame_id=str(msg.header.frame_id),
                orientation_xyzw=np.array(
                    [msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w],
                    dtype=np.float64,
                ),
                angular_velocity=np.array(
                    [
                        msg.angular_velocity.x,
                        msg.angular_velocity.y,
                        msg.angular_velocity.z,
                    ],
                    dtype=np.float64,
                ),
                linear_acceleration=np.array(
                    [
                        msg.linear_acceleration.x,
                        msg.linear_acceleration.y,
                        msg.linear_acceleration.z,
                    ],
                    dtype=np.float64,
                ),
            )
        )
    samples.sort(key=lambda sample: sample.stamp)
    _print_imu_statistics(samples, topic)
    return samples


def _print_imu_statistics(samples: list[ImuSample], topic: str) -> None:
    print(f"[IMU] topic={topic}")
    print(f"[IMU] count={len(samples)}")
    if not samples:
        print("[IMU] time range=unavailable")
        print("[IMU] mean dt=nan")
        print("[IMU] frequency=nan")
        print("[IMU] accel norm mean=nan")
        print("[IMU] gyro norm mean=nan")
        return
    stamps = np.array([sample.stamp for sample in samples])
    positive_dt = np.diff(stamps)
    positive_dt = positive_dt[positive_dt > 0]
    mean_dt = float(np.mean(positive_dt)) if len(positive_dt) else float("nan")
    frequency = 1.0 / mean_dt if np.isfinite(mean_dt) and mean_dt > 0 else float("nan")
    accel_mean = float(
        np.mean([np.linalg.norm(sample.linear_acceleration) for sample in samples])
    )
    gyro_mean = float(
        np.mean([np.linalg.norm(sample.angular_velocity) for sample in samples])
    )
    print(f"[IMU] time range={stamps[0]:.9f} .. {stamps[-1]:.9f}")
    print(f"[IMU] mean dt={mean_dt:.6f} s")
    print(f"[IMU] frequency={frequency:.3f} Hz")
    print(f"[IMU] accel norm mean={accel_mean:.6f} m/s^2")
    print(f"[IMU] gyro norm mean={gyro_mean:.6f} rad/s")

