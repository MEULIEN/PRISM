"""XDen-1K reference: the X-ray reconstruction registered to the mesh grid.

XDen-1K provides, per object, a volume of linear attenuation coefficients
(``optimized_lac.nii.gz``, reconstructed from two X-ray views, one constant
value per part), the density assigned to each part
(``part_lac_density.json``) and a point cloud of the occupied voxels in the
mesh frame (``dense_pc.ply``). This module brings the volume into the frame
of the metric mesh and resamples it on the 64^3 mesh grid.

The reference is therefore a *reconstruction* with one density value per
part. It is not a direct measurement of density, and its mass is the
integral of the reconstructed field, not a weighed mass.

Registration (no model output is involved)
-------------------------------------------
Candidate affine maps ``mesh point = voxel index @ L.T + t``:

* ``pc``    least-squares fit of the occupied voxel indices to the dataset's
            own mesh-frame point cloud (used when the fit is exact);
* ``axes``  the best of the PCA-axis alignments (8 sign choices) and the 48
            signed axis permutations, by IoU on the mesh grid;

each with three translations: as given, bounding-box centres matched,
centroids matched. The candidate with the highest ``IoU + purity`` is kept:
IoU between the filled X-ray occupancy and the filled mesh solid; purity =
share of the vertices of each mesh part that fall into that part's dominant
constant-attenuation region.

Density
-------
Voxels whose attenuation matches a part listed in ``part_lac_density.json``
take that part's density; other voxels use ``LAC / 0.17`` (g/cm^3). Mass,
centre of mass and inertia are integrated at the full resolution of the
X-ray volume; the grid density is the volume averaged over each grid voxel.
"""
from __future__ import annotations

import itertools
import json
import zlib
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage

from ..data.nifti import load_nifti

LAC_TO_DENSITY = 0.17
SIGNED_PERMUTATIONS = [(p, s) for p in itertools.permutations(range(3)) for s in itertools.product([1, -1], repeat=3)]


def _pca_axes(points: np.ndarray):
    centre = points.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov((points - centre).T))
    return centre, vectors[:, ::-1]


def _axis_alignment(occupancy: np.ndarray, grid: dict, solid: np.ndarray, voxel: float):
    """Rotation by PCA axes or signed axis permutation that maximises the grid IoU."""
    n = solid.shape[0]
    origin, pitch = grid["origin"], grid["pitch"]
    xray_points = (np.argwhere(occupancy) + 0.5) * voxel
    mesh_points = origin + (np.argwhere(solid) + 0.5) * pitch
    xray_centre, xray_axes = _pca_axes(xray_points)
    mesh_centre, mesh_axes = _pca_axes(mesh_points)
    xray_box = (xray_points.min(axis=0) + xray_points.max(axis=0)) / 2
    mesh_box = origin + pitch * n / 2
    candidates = [(mesh_axes @ np.diag(signs) @ xray_axes.T, xray_centre, mesh_centre)
                  for signs in itertools.product([1, -1], repeat=3)]
    for permutation, signs in SIGNED_PERMUTATIONS:
        rotation = np.zeros((3, 3))
        rotation[np.arange(3), list(permutation)] = signs
        candidates.append((rotation, xray_box, mesh_box))
    best_iou, best = -1.0, None
    for rotation, c0, c1 in candidates:
        moved = (xray_points - c0) @ rotation.T + c1
        ijk = np.floor((moved - origin) / pitch).astype(int)
        inside = ((ijk >= 0) & (ijk < n)).all(axis=1)
        volume = np.zeros((n, n, n), dtype=bool)
        volume[ijk[inside, 0], ijk[inside, 1], ijk[inside, 2]] = True
        volume = ndimage.binary_fill_holes(ndimage.binary_closing(volume, iterations=2))
        iou = (volume & solid).sum() / max((volume | solid).sum(), 1)
        if iou > best_iou:
            best_iou, best = iou, (rotation, c0, c1)
    rotation, c0, c1 = best
    return rotation * voxel, (0.5 * voxel - c0) @ rotation.T + c1


def integrate_points(rho: np.ndarray, positions: np.ndarray, cell_volume: float):
    """Mass, centre of mass and inertia about it of point masses ``rho * cell_volume``."""
    mass = rho.sum() * cell_volume
    com = (rho[:, None] * positions).sum(axis=0) * cell_volume / mass
    r = positions - com
    inertia = np.eye(3) * (rho * (r ** 2).sum(axis=1)).sum() - np.einsum("n,na,nb->ab", rho, r, r)
    return float(mass), com, inertia * cell_volume


def part_densities(lac_values: np.ndarray, part_table: dict) -> np.ndarray:
    """Density (kg/m^3) of each occupied X-ray voxel from the per-part table."""
    listed = [p for p in part_table.values() if p.get("LAC")]
    lacs = np.array([p["LAC"] for p in listed])
    densities = np.array([p["Density"] for p in listed])
    nearest = np.abs(lac_values[:, None] - lacs[None]).argmin(axis=1)
    matched = np.abs(lac_values - lacs[nearest]) < 1e-3 * np.maximum(lacs[nearest], 1e-3)
    return np.where(matched, densities[nearest], lac_values / LAC_TO_DENSITY) * 1000.0


def register_reference(raw_dir, grid: dict, unit_m: float, voxel_m: float, object_id="0") -> dict:
    """Register the X-ray reconstruction of one XDen-1K object to its mesh grid.

    Parameters
    ----------
    raw_dir : directory with ``optimized_lac.nii.gz``, ``mesh.glb``,
        ``dense_pc.ply`` and ``part_lac_density.json``
    grid : voxel grid of the metric mesh
    unit_m : metres per unit of the original ``mesh.glb``
    voxel_m : edge of an X-ray voxel in metres
    object_id : seeds the vertex subsample used for the purity score

    Returns
    -------
    dict with ``rho`` (n^3 float16, kg/m^3 on the mesh grid), ``mass_kg``,
    ``com`` (mesh frame, m), ``inertia`` (about the CoM, kg m^2), ``iou``,
    ``purity``, ``choice`` (name of the selected registration), ``L``, ``t``.
    """
    raw_dir = Path(raw_dir)
    lac, _ = load_nifti(raw_dir / "optimized_lac.nii.gz")
    lac = np.asarray(lac, dtype=np.float32)
    occupied_idx = np.argwhere(lac > 0)
    occupancy = ndimage.binary_fill_holes(lac > 0)
    occupancy_f = occupancy.astype(np.float32)
    filled_idx = np.argwhere(occupancy)

    n = grid["solid"].shape[0]
    pitch = float(grid["pitch"])
    solid = ndimage.binary_fill_holes(grid["solid"])
    centres = grid["origin"] + (np.indices((n, n, n)).reshape(3, -1).T + 0.5) * pitch
    solid_centres = centres[solid.ravel()]
    solid_box = (solid_centres.min(axis=0) + solid_centres.max(axis=0)) / 2
    solid_centroid = solid_centres.mean(axis=0)

    try:
        seed = int(object_id)
    except (TypeError, ValueError):
        seed = zlib.crc32(str(object_id).encode())
    rng = np.random.default_rng([0, seed])
    scene = trimesh.load(str(raw_dir / "mesh.glb"), process=False)
    parts = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph.get(node)
        vertices = trimesh.transform_points(np.asarray(scene.geometry[name].vertices), transform) * unit_m
        parts.append(vertices[rng.choice(len(vertices), min(1500, len(vertices)), replace=False)])
    del scene

    def score(L, t):
        inverse = np.linalg.inv(L)
        sampled = ndimage.map_coordinates(occupancy_f, ((centres - t) @ inverse.T).T, order=0,
                                          mode="constant", cval=0.0).reshape(n, n, n) > 0.5
        iou = float((sampled & solid).sum() / max((sampled | solid).sum(), 1))
        total = hits = 0
        for vertices in parts:
            ijk = np.round((vertices - t) @ inverse.T).astype(int)
            inside = ((ijk >= 0) & (ijk < np.array(lac.shape))).all(axis=1)
            values = lac[ijk[inside, 0], ijk[inside, 1], ijk[inside, 2]]
            _, counts = np.unique(values[values > 0], return_counts=True)
            total += len(vertices)
            hits += int(counts.max()) if len(counts) else 0
        return iou, hits / max(total, 1)

    candidates = {}
    cloud = np.asarray(trimesh.load(str(raw_dir / "dense_pc.ply"), process=False).vertices, dtype=float)
    if len(cloud) == len(occupied_idx):
        design = np.hstack([occupied_idx, np.ones((len(occupied_idx), 1))])
        solution = np.linalg.lstsq(design, cloud, rcond=None)[0]
        if float(np.abs(design @ solution - cloud).max()) < 2e-3:
            candidates["pc"] = (solution[:3].T * unit_m, solution[3] * unit_m)
    candidates["axes"] = _axis_alignment(occupancy, grid, solid, voxel_m)
    for name in list(candidates):
        L, t = candidates[name]
        moved = filled_idx @ L.T + t
        candidates[name + "+bbox"] = (L, t + solid_box - (moved.min(axis=0) + moved.max(axis=0)) / 2)
        candidates[name + "+centroid"] = (L, t + solid_centroid - moved.mean(axis=0))
    scores = {name: score(*candidates[name]) for name in candidates}
    choice = max(scores, key=lambda name: scores[name][0] + scores[name][1])
    L, t = candidates[choice]
    iou, purity = scores[choice]

    part_table = json.loads((raw_dir / "part_lac_density.json").read_text())
    values = lac[lac > 0]
    rho_values = part_densities(values, part_table)
    positions = occupied_idx @ L.T + t
    mass, com, inertia = integrate_points(rho_values.astype(np.float64), positions, float(abs(np.linalg.det(L))))
    volume = np.zeros(lac.shape, dtype=np.float32)
    volume[lac > 0] = rho_values
    window = int(round(pitch / np.linalg.norm(L, axis=0).mean()))
    smoothed = ndimage.uniform_filter(volume, size=window) if window > 1 else volume
    rho = ndimage.map_coordinates(smoothed, ((centres - t) @ np.linalg.inv(L).T).T, order=1,
                                  mode="constant", cval=0.0).reshape(n, n, n)
    return {"rho": rho.astype(np.float16), "mass_kg": mass, "com": com, "inertia": inertia,
            "iou": iou, "purity": purity, "choice": choice, "L": L, "t": t}
