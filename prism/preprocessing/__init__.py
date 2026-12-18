"""Pre-processing of one object: voxel grid, descriptors, views, image features,
appearance lifting, PCA and (XDen-1K) registration of the X-ray reference.

Modules that need optional dependencies (``render``: pyrender; ``encoders``
and ``lifting``: torch / transformers) are imported explicitly by the caller.
"""
from .descriptors import DESCRIPTOR_NAMES, grid_descriptors, mesh_descriptors, object_descriptors
from .voxelize import filled_solid, load_grid, save_grid, voxelize_mesh

__all__ = ["DESCRIPTOR_NAMES", "grid_descriptors", "mesh_descriptors", "object_descriptors",
           "filled_solid", "load_grid", "save_grid", "voxelize_mesh"]
