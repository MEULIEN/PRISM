"""Metric voxel grid of a mesh.

The surface is sampled densely and binned into an ``n^3`` grid centred on the
bounding box; everything that cannot be reached from outside the surface
voxels is solid. The grid pitch is ``longest extent / (n - margin)`` so that
a margin of empty voxels surrounds the object (``n = 64``, ``margin = 4``:
pitch = longest extent / 60). No label is read.
"""
from __future__ import annotations

import numpy as np
import trimesh
from scipy import ndimage

GRID_SIZE = 64


def load_geometries(mesh) -> list:
    """Return the list of ``trimesh.Trimesh`` geometries of a mesh file or scene,
    with the scene-graph transforms applied."""
    if not isinstance(mesh, (trimesh.Trimesh, trimesh.Scene)):
        mesh = trimesh.load(str(mesh), process=False)
    if isinstance(mesh, trimesh.Scene):
        return list(mesh.dump())
    return [mesh]


def voxelize_mesh(mesh, n: int = GRID_SIZE, margin: int = 4, n_samples: int = 300000, seed: int = 0) -> dict:
    """Voxelise a mesh (file path, ``Trimesh`` or ``Scene``; coordinates in metres).

    Returns
    -------
    dict with
        solid    (n, n, n) bool: surface voxels and the space they enclose
        surf     (n, n, n) bool: voxels that contain surface samples
        origin   (3,) position of the corner of voxel (0, 0, 0)
        pitch    voxel edge length
        extents  (3,) bounding-box extents of the mesh
    """
    geometries = load_geometries(mesh)
    low = np.min([g.bounds[0] for g in geometries], axis=0)
    high = np.max([g.bounds[1] for g in geometries], axis=0)
    extents = high - low
    pitch = float(extents.max()) / (n - margin)
    origin = (low + high) / 2.0 - pitch * n / 2.0

    areas = np.array([g.area for g in geometries])
    rng = np.random.default_rng(seed)
    surf = np.zeros((n, n, n), dtype=bool)
    for geometry, area in zip(geometries, areas):
        count = max(2000, int(n_samples * area / areas.sum()))
        points, _ = trimesh.sample.sample_surface(geometry, count, seed=int(rng.integers(1 << 30)))
        ijk = np.clip(np.floor((points - origin) / pitch).astype(int), 0, n - 1)
        surf[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True

    outside = ndimage.label(~surf)[0]
    solid = outside != outside[0, 0, 0]
    return {"solid": solid, "surf": surf, "origin": origin, "pitch": pitch, "extents": extents}


def filled_solid(solid: np.ndarray) -> np.ndarray:
    """Integration domain of the density field: the solid with every enclosed hole filled."""
    return ndimage.binary_fill_holes(np.asarray(solid))


def save_grid(path, grid: dict) -> None:
    np.savez_compressed(path, solid=grid["solid"], surf=grid["surf"], origin=grid["origin"],
                        pitch=grid["pitch"], extents=grid["extents"])


def load_grid(path) -> dict:
    with np.load(path) as z:
        return {"solid": z["solid"], "surf": z["surf"], "origin": z["origin"].copy(),
                "pitch": float(z["pitch"]), "extents": z["extents"].copy()}
