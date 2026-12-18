"""Mass, centre of mass and inertia tensor of a density field on a voxel grid.

Conventions
-----------
* The grid has ``n`` voxels per axis and a metric ``pitch`` (metres). Voxel
  ``(i, j, k)`` has its centre at ``origin + (index + 0.5) * pitch``.
* Each voxel is treated as a point mass at its centre. The own inertia of a
  cubic voxel (``m * pitch**2 / 6`` on the diagonal) can be added with
  ``voxel_inertia=True``; the reported experiments do not add it (the
  difference is about 0.25 % for a box that is 20 voxels wide).
* The inertia tensor is expressed about the centre of mass, in the axes of
  the mesh frame.
"""
from __future__ import annotations

import numpy as np


def voxel_centres(n: int, pitch: float, origin=None) -> np.ndarray:
    """Coordinates of the voxel centres, shape ``(n, n, n, 3)``.

    ``origin`` is the position of the corner of voxel ``(0, 0, 0)``; without
    it the coordinates are relative to that corner (grid frame).
    """
    axis = (np.arange(n) + 0.5) * pitch
    centres = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    if origin is not None:
        centres = centres + np.asarray(origin, dtype=np.float64)
    return centres


def moments(density: np.ndarray, pitch: float, origin=None, voxel_inertia: bool = False):
    """Integrate a density volume.

    Parameters
    ----------
    density : (n, n, n) array
        Mass per unit volume of every voxel (any consistent unit; kg/m^3 with
        a pitch in metres gives kilograms and kg m^2).
    pitch : float
        Edge length of a voxel.
    origin : (3,) array, optional
        Corner of voxel (0, 0, 0). If omitted the centre of mass is returned
        in the grid frame.
    voxel_inertia : bool
        Add the own inertia of each cubic voxel.

    Returns
    -------
    mass : float
    com : (3,) array
    inertia : (3, 3) array, about the centre of mass
    """
    density = np.asarray(density)
    weights = density.astype(np.float64) * pitch ** 3
    mass = weights.sum()
    centres = voxel_centres(density.shape[0], pitch)
    com = (weights[..., None] * centres).sum(axis=(0, 1, 2)) / max(mass, 1e-300)
    offset = centres - com
    r2 = (offset ** 2).sum(axis=-1)
    inertia = np.eye(3) * (weights * r2).sum() - np.einsum("ijk,ijka,ijkb->ab", weights, offset, offset)
    if voxel_inertia:
        inertia = inertia + np.eye(3) * (mass * pitch ** 2 / 6.0)
    if origin is not None:
        com = com + np.asarray(origin, dtype=np.float64)
    return float(mass), com, inertia


def density_from_unit_field(unit_field: np.ndarray, mass: float, pitch: float) -> np.ndarray:
    """Absolute density ``rho = mass * q / voxel volume`` from a unit-mass field ``q``."""
    return np.asarray(unit_field, dtype=np.float64) * float(mass) / pitch ** 3


def principal_moments(inertia: np.ndarray):
    """Principal moments (ascending) and the matching axes (columns)."""
    values, vectors = np.linalg.eigh(np.asarray(inertia, dtype=np.float64))
    return values, vectors


def physical_properties(unit_field: np.ndarray, mass: float, pitch: float, origin=None,
                        voxel_inertia: bool = False) -> dict:
    """All physical outputs of the pipeline for one object.

    ``unit_field`` is a non-negative field that sums to one over the grid and
    ``mass`` the predicted (or known) mass in kilograms. The returned mass is
    the integral of the density, which equals ``mass`` by construction.
    """
    rho = density_from_unit_field(unit_field, mass, pitch)
    total, com, inertia = moments(rho, pitch, origin=origin, voxel_inertia=voxel_inertia)
    values, vectors = principal_moments(inertia)
    return {
        "mass_kg": total,
        "com_m": com,
        "inertia_kg_m2": inertia,
        "principal_moments_kg_m2": values,
        "principal_axes": vectors,
        "density_kg_m3": rho,
    }
