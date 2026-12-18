"""Synthetic volumes with closed-form physical properties."""
import numpy as np

N = 64


def box_mask(shape_voxels, n=N):
    """Axis-aligned box of ``shape_voxels`` voxels centred in an n^3 grid."""
    mask = np.zeros((n, n, n), dtype=bool)
    start = [(n - s) // 2 for s in shape_voxels]
    mask[start[0]:start[0] + shape_voxels[0], start[1]:start[1] + shape_voxels[1],
         start[2]:start[2] + shape_voxels[2]] = True
    return mask


def sphere_mask(radius_voxels, n=N):
    axis = np.arange(n) + 0.5 - n / 2
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    return x ** 2 + y ** 2 + z ** 2 <= radius_voxels ** 2


def fake_grid(solid, pitch=0.002):
    """Grid dict as written by the voxeliser, for a given solid mask."""
    from scipy import ndimage

    surf = solid & ~ndimage.binary_erosion(solid)
    occupied = np.argwhere(solid)
    extents = (occupied.max(axis=0) - occupied.min(axis=0) + 1) * pitch
    return {"solid": solid, "surf": surf, "origin": np.zeros(3), "pitch": pitch, "extents": extents}
