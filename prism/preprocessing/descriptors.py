"""The 28 object descriptors: 16 from the mesh, 12 from the voxel grid.

Mesh descriptors (lengths in metres): logs of the three sorted extents, logs
of six size measures (bounding-box volume, convex-hull volume, voxel-filled
volume, voxel-shell volume, signed volume, surface area) and seven log
ratios between them.

Grid descriptors: logs of the solid / surface / filled volumes, their ratios,
statistics of the depth below the surface, number of solid voxels and pitch.
Index 2 of the grid descriptors (``ln_V_filled``) is the log of the filled
volume that the mass model uses as its volume term.
"""
from __future__ import annotations

import numpy as np
import trimesh
from scipy import ndimage

SIZE_KEYS = ["bbox", "hull_vol", "voxfill_vol", "voxshell_vol", "signed_vol", "area"]
MESH_NAMES = (["ln_e1", "ln_e2", "ln_e3"] + ["ln_" + k for k in SIZE_KEYS]
              + ["hull/bbox", "fill/hull", "shell/fill", "signed/fill", "area^1.5/hull", "e3/e1", "e2/e1"])
GRID_NAMES = ["ln_V_solid", "ln_V_surf", "ln_V_filled", "solid/bbox", "surf/solid", "solid/filled",
              "ln_edt_max", "ln_edt_mean", "ln_edt_p90", "edt_mean/size", "ln_n_solid_vox", "ln_pitch"]
DESCRIPTOR_NAMES = MESH_NAMES + GRID_NAMES
LN_FILLED_VOLUME = len(MESH_NAMES) + GRID_NAMES.index("ln_V_filled")


def _load_single_mesh(path) -> trimesh.Trimesh:
    mesh = trimesh.load(str(path), force="mesh", process=False, skip_materials=True)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"no faces in {path}")
    return trimesh.Trimesh(vertices=np.asarray(mesh.vertices, dtype=float), faces=np.asarray(mesh.faces), process=False)


def _voxel_fill(mesh: trimesh.Trimesh, n: int = 48):
    """Volume enclosed by the outer shape and volume of the voxelised shell (bounded memory)."""
    extents = mesh.extents
    pitch = float(extents.max()) / n
    points, _ = trimesh.sample.sample_surface(mesh, min(400000, max(20000, 40 * n * n)), seed=0)
    ijk = np.floor((points - mesh.bounds[0]) / pitch).astype(int) + 1
    shape = np.ceil(extents / pitch).astype(int) + 3
    shell = np.zeros(shape, dtype=bool)
    ijk = np.clip(ijk, 0, shape - 1)
    shell[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    shell = ndimage.binary_dilation(shell)
    outside = ndimage.label(~shell)[0]
    solid = ndimage.binary_erosion(outside != outside[0, 0, 0])
    return float(solid.sum() * pitch ** 3), float(shell.sum() * pitch ** 3)


def describe_mesh(path) -> dict:
    """Raw geometric measures of a mesh file (units of the file)."""
    mesh = _load_single_mesh(path)
    triangles = mesh.vertices[mesh.faces]
    signed = float(np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6.0)
    try:
        hull = float(mesh.convex_hull.volume)
    except Exception:
        hull = float("nan")
    fill, shell = _voxel_fill(mesh)
    return {
        "extents": [float(x) for x in np.sort(mesh.extents)[::-1]],
        "bbox": float(np.prod(mesh.extents)),
        "area": float(mesh.area),
        "signed_vol": signed,
        "hull_vol": hull,
        "voxfill_vol": fill,
        "voxshell_vol": shell,
        "n_faces": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
    }


def mesh_descriptors(measures: dict) -> np.ndarray:
    """16 scale-carrying log descriptors and shape ratios from ``describe_mesh``."""
    e = np.maximum(np.array(measures["extents"], dtype=float), 1e-6)
    v = [max(abs(measures[k]), 1e-12) for k in SIZE_KEYS]
    features = list(np.log(e)) + list(np.log(v))
    features += [np.log(v[1] / v[0]), np.log(v[2] / v[1]), np.log(v[3] / v[2]), np.log(v[4] / v[2]),
                 np.log(v[5] ** 1.5 / v[1]), np.log(e[2] / e[0]), np.log(e[1] / e[0])]
    return np.array(features, dtype=float)


def grid_descriptors(grid: dict) -> np.ndarray:
    """12 descriptors of the voxel grid (``solid`` is the unfilled solid of the grid file)."""
    solid, surf, pitch = grid["solid"], grid["surf"], float(grid["pitch"])
    n = solid.shape[0]
    filled = ndimage.binary_fill_holes(solid)
    depth = ndimage.distance_transform_edt(solid) * pitch
    d = depth[solid]

    def volume(mask):
        return max(float(mask.sum()) * pitch ** 3, 1e-12)

    return np.array([
        np.log(volume(solid)), np.log(volume(surf)), np.log(volume(filled)),
        volume(solid) / (n * pitch) ** 3, volume(surf) / volume(solid), volume(solid) / volume(filled),
        np.log(d.max()), np.log(d.mean()), np.log(np.quantile(d, 0.9)),
        d.mean() / ((n - 4) * pitch), np.log(solid.sum()), np.log(pitch),
    ])


def object_descriptors(mesh_path, grid: dict) -> np.ndarray:
    """The 28 descriptors of one object (mesh in metres and its voxel grid)."""
    return np.concatenate([mesh_descriptors(describe_mesh(mesh_path)), grid_descriptors(grid)])
