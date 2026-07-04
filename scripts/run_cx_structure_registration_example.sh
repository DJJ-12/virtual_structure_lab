#!/usr/bin/env bash
set -euo pipefail

BAG=${1:-/home/mt/dataset/20260329}
IDX0=${IDX0:-0}
IDX1=${IDX1:-1}

python scripts/run_structure_field_registration.py \
  --bag "$BAG" \
  --topic /cx/cloud \
  --imu_topic /imu_data \
  --idx0 "$IDX0" --idx1 "$IDX1" \
  --n_scan 0 \
  --horizon_scan 1800 \
  --voxel 0.15 \
  --ring4_min_confidence 0.05 \
  --initial_mode imu \
  --imu_rotation_source auto \
  --imu_use_translation \
  --field_radius 0.8 \
  --field_sigma 0.35 \
  --lambda_support 0.05 \
  --max_residual_points 5000 \
  --max_nfev 50 \
  --results_dir results_cx_structure_registration
