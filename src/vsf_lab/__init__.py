"""Virtual local geometric structure repeatability and registration experiments."""

from .rosbag_reader import PointCloudFrame
from .structure_vector import StructureField, compute_virtual_structure_vectors
from .range_structure import compute_ring4_structure_field
from .repeatability import MatchResult, RepeatabilityResult, compute_repeatability
from .observability import analyze_hessian
from .structure_field_registration import structure_tensor_residuals_and_jacobian
from .submap import StructureKeyframe, StructureSubmap

__all__ = [
    "PointCloudFrame",
    "StructureField",
    "MatchResult",
    "RepeatabilityResult",
    "compute_virtual_structure_vectors",
    "compute_ring4_structure_field",
    "compute_repeatability",
    "structure_tensor_residuals_and_jacobian",
    "analyze_hessian",
    "StructureKeyframe",
    "StructureSubmap",
]
