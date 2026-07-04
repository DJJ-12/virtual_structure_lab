#!/usr/bin/env bash
set -euo pipefail

BAG=${1:-/home/mt/dataset/20260329}
IDX0=${IDX0:-0}
IDX1=${IDX1:-1}

python scripts/run_two_frame.py \
  --bag "$BAG" \
  --topic /cx/cloud \
  --imu_topic /imu_data \
  --idx0 "$IDX0" --idx1 "$IDX1" \
  --structure_method ring4 \
  --n_scan 0 \
  --horizon_scan 1800 \
  --voxel 0.15 \
  --ring4_min_confidence 0.05 \
  --align imu \
  --imu_rotation_source auto \
  --imu_use_translation \
  --match_radius 0.5 \
  --compute_discriminability \
  --results_dir results_cx_repeatability
