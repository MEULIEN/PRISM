"""PRISM: mass, internal density field, centre of mass and inertia tensor of an
object from its textured 3-D mesh and images.

Sub-packages
------------
data                 dataset access, object store, splits, NIfTI reader
preprocessing        voxel grid, mesh descriptors, rendering, image encoders,
                     appearance lifting, PCA, X-ray reference registration
density              per-voxel feature groups and unit-mass field utilities
models               mass model, tree field, neural field
physical_properties  mass, centre of mass and inertia tensor from a field
calibration          split-conformal sets
evaluation           metrics and paired statistics
"""

__version__ = "1.0.0"
