#!/usr/bin/env python3
"""Compatibility wrapper for the pure ring4 continuous structure-field registration.

Older experimental branches used this script name for a pipeline that performed
voxel downsampling before radius-neighborhood structure extraction. That order
is not valid for the ring-image four-neighborhood method. This wrapper forwards
all arguments to scripts/run_structure_field_registration.py, whose pipeline is:

    filter -> ring4 structure on original scan -> structure-aware voxel
    downsample -> continuous tensor field -> pure tensor residual optimization.
"""
from __future__ import annotations

import runpy
from pathlib import Path

if __name__ == "__main__":
    target = Path(__file__).with_name("run_structure_field_registration.py")
    runpy.run_path(str(target), run_name="__main__")
