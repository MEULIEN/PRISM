"""Appearance lifting: DINOv3 patch features back-projected to the surface voxels.

Each surface voxel of the grid is projected into the ten standard views.
A voxel is visible in a view when no other surface voxel lies more than two
voxels in front of it in its image cell (a z-buffer over the surface voxels
themselves; nothing is rendered). The feature of a voxel is the mean, over
the views that see it, of the bilinearly interpolated DINOv3 patch map.
"""
from __future__ import annotations

import numpy as np

from .views import DEFAULT_VIEWS, camera_poses, project


def grid_bounds(grid: dict) -> np.ndarray:
    """Bounding box of the mesh (2 x 3) recovered from the grid file."""
    n = grid["solid"].shape[0]
    low = grid["origin"] + grid["pitch"] * n / 2 - grid["extents"] / 2
    return np.array([low, low + grid["extents"]])


def surface_points(grid: dict):
    """Flat indices and world coordinates of the centres of the surface voxels."""
    surf = grid["surf"]
    idx = np.flatnonzero(surf)
    points = grid["origin"] + (np.argwhere(surf) + 0.5) * float(grid["pitch"])
    return idx, points


def visible(u: np.ndarray, v: np.ndarray, z: np.ndarray, pitch: float, focal: float, size: int) -> np.ndarray:
    """Visibility of projected surface voxels from a coarse z-buffer.

    Image cells are 1.5 projected voxel footprints wide (at least 2 pixels);
    a voxel is visible when it is inside the image, in front of the camera
    and at most two voxel pitches behind the closest voxel of its cell.
    """
    cell = max(2.0, 1.5 * focal * pitch / float(np.median(z)))
    n_cells = int(np.ceil(size / cell)) + 2
    cu = np.clip((u / cell).astype(int) + 1, 0, n_cells - 1)
    cv = np.clip((v / cell).astype(int) + 1, 0, n_cells - 1)
    zbuffer = np.full((n_cells, n_cells), np.inf)
    np.minimum.at(zbuffer, (cv, cu), z)
    return (z > 0) & (u >= 0) & (u < size) & (v >= 0) & (v < size) & (z <= zbuffer[cv, cu] + 2.0 * pitch)


def lift_features(grid: dict, images: list, encoders, views: dict = DEFAULT_VIEWS) -> dict:
    """Lift the DINOv3 patch features of the rendered views to the surface voxels.

    Parameters
    ----------
    grid : voxel grid of the object
    images : the ten rendered views (PIL images, ``views['size']`` pixels)
    encoders : :class:`prism.preprocessing.encoders.ImageEncoders`

    Returns
    -------
    dict with ``idx`` (n_surface,) int32 flat voxel indices, ``feat``
    (n_surface, 1024) float16, ``nvis`` (n_surface,) uint8 number of views
    that see each voxel.
    """
    import torch

    size = views["size"]
    pitch = float(grid["pitch"])
    idx, points = surface_points(grid)
    poses = camera_poses(grid_bounds(grid), views)
    tokens = encoders.dino_patch_tokens(images)
    side = int(round(tokens.shape[1] ** 0.5))
    maps = tokens.view(len(images), side, side, -1).permute(0, 3, 1, 2)
    device = maps.device
    total = torch.zeros(len(idx), maps.shape[1], device=device)
    count = torch.zeros(len(idx), device=device)
    for k, pose in enumerate(poses):
        u, v, z, focal = project(points, pose, size, views["yfov_deg"])
        seen = visible(u, v, z, pitch, focal, size)
        if not seen.any():
            continue
        coords = np.stack([u[seen] / size * 2 - 1, v[seen] / size * 2 - 1], axis=-1)
        sample_grid = torch.tensor(coords, dtype=torch.float32, device=device)[None, :, None]
        sampled = torch.nn.functional.grid_sample(maps[k:k + 1], sample_grid, mode="bilinear",
                                                  align_corners=False)[0, :, :, 0].T
        rows = torch.tensor(np.flatnonzero(seen), device=device)
        total[rows] += sampled
        count[rows] += 1
    feat = (total / count.clamp_min(1)[:, None]).cpu().numpy().astype(np.float16)
    if not np.isfinite(feat).all():
        raise FloatingPointError("non-finite lifted features")
    return {"idx": idx.astype(np.int32), "feat": feat, "nvis": count.cpu().numpy().astype(np.uint8)}
