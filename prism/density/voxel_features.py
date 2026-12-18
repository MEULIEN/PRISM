"""Per-voxel feature groups of the density-field models.

Every voxel of the filled solid is one sample. Its feature vector is the
concatenation of *feature groups*; the groups used by a model are listed in
the configuration file (``field.feature_groups``). All groups are computed
from the mesh, the renders and the object descriptors only: no label.

Registered groups
-----------------
geometry     (10)  depth below the surface (metres, relative to the deepest
                   voxel, log), position in the bounding box of the solid
                   (signed 3, absolute 3, norm)
appearance   (2K)  K principal components of the lifted image feature of the
                   nearest surface voxel, and their difference from the
                   object's mean surface feature (K = 128 in the final system)
descriptors  (28)  the object descriptors, repeated for every voxel
context      (10)  solid chord length through the voxel along each axis (m),
                   shortest chord (m, log, relative to the grid), shortest /
                   longest chord, local solid fraction (5^3, 11^3 windows),
                   mean depth in a 5^3 window (m)
multiscale   (12)  solid fraction (21^3, 31^3), mean depth (11^3, 21^3, m),
                   position relative to the solid centroid in gyration radii
                   (3 + norm), depth / local maximum depth (11^3), relative
                   cross-section area of the slice through the voxel per axis

Adding a group: see docs/architecture.md.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy import ndimage

FEATURE_GROUPS: dict[str, Callable] = {}


def register_group(name: str):
    """Decorator that registers a per-voxel feature group under ``name``."""
    def decorator(fn):
        if name in FEATURE_GROUPS:
            raise KeyError(f"feature group '{name}' is already registered")
        FEATURE_GROUPS[name] = fn
        return fn
    return decorator


class VoxelContext:
    """Per-object volumes shared by the feature groups.

    Parameters
    ----------
    grid : dict
        Voxel grid (``solid``, ``surf``, ``pitch``, ...), see ``preprocessing.voxelize``.
    descriptors : (28,) array
        Object descriptors.
    appearance : dict, optional
        ``idx`` (flat indices of the surface voxels), ``feat`` (n_surface, K)
        PCA-reduced lifted features, ``nvis`` (number of views that see each
        surface voxel). Needed by the ``appearance`` group only.
    extras : dict, optional
        Anything else a custom feature group needs. ``ObjectData.context``
        passes ``{"object_dir": <directory of the object>}`` so that a group
        can read an additional per-object file.

    Attributes
    ----------
    solid      filled solid (integration domain), (n, n, n) bool
    w_all      flat indices of the solid voxels
    depth      Euclidean distance to the outside, in voxels
    nearest    flat index of the nearest surface voxel, for every grid voxel
    low, high  index bounds of the solid (high exclusive)
    """

    def __init__(self, grid: dict, descriptors=None, appearance: dict | None = None, extras: dict | None = None):
        self.extras = dict(extras or {})
        self.n = grid["solid"].shape[0]
        self.pitch = float(grid["pitch"])
        self.solid = ndimage.binary_fill_holes(np.asarray(grid["solid"]))
        self.w_all = np.flatnonzero(self.solid)
        self.descriptors = None if descriptors is None else np.asarray(descriptors)
        self.depth = ndimage.distance_transform_edt(self.solid)
        occupied = np.argwhere(self.solid)
        self.low = occupied.min(axis=0)
        self.high = occupied.max(axis=0) + 1

        self.surface_idx = np.flatnonzero(grid["surf"]) if appearance is None else np.asarray(appearance["idx"])
        surface = np.zeros(self.n ** 3, dtype=bool)
        surface[self.surface_idx] = True
        _, nearest = ndimage.distance_transform_edt(~surface.reshape(self.n, self.n, self.n), return_indices=True)
        self.nearest = np.ravel_multi_index(nearest, (self.n,) * 3).ravel()

        self.appearance = None
        self.appearance_mean = None
        if appearance is not None:
            feat = np.asarray(appearance["feat"]).astype(np.float32)
            seen = np.asarray(appearance["nvis"]) > 0
            self.appearance = feat
            self.appearance_mean = feat[seen].mean(axis=0) if seen.any() else np.zeros(feat.shape[1], np.float32)
        self._cache: dict = {}

    def xyz(self, w: np.ndarray) -> np.ndarray:
        """Integer grid coordinates of flat indices ``w`` as float32, shape (len(w), 3)."""
        return np.array(np.unravel_index(w, (self.n,) * 3)).T.astype(np.float32)

    def box_position(self, w: np.ndarray) -> np.ndarray:
        """Position in the bounding box of the solid, in [-0.5, 0.5] per axis."""
        return (self.xyz(w) + 0.5 - self.low) / (self.high - self.low) - 0.5

    def cached(self, key: str, compute: Callable):
        """Volumes that are expensive and identical for every voxel request."""
        if key not in self._cache:
            self._cache[key] = compute()
        return self._cache[key]


def _box_mean(volume: np.ndarray, size: int) -> np.ndarray:
    return ndimage.uniform_filter(volume, size, mode="constant")


@register_group("geometry")
def geometry(ctx: VoxelContext, w: np.ndarray) -> np.ndarray:
    depth = ctx.depth.ravel()[w]
    rel = ctx.box_position(w)
    return np.c_[depth * ctx.pitch, depth / max(ctx.depth.max(), 1), np.log(depth * ctx.pitch + 1e-4),
                 rel, np.abs(rel), np.linalg.norm(rel, axis=1)]


@register_group("appearance")
def appearance(ctx: VoxelContext, w: np.ndarray) -> np.ndarray:
    if ctx.appearance is None:
        raise ValueError("the 'appearance' group needs the lifted appearance features of the object")
    position = ctx.cached("surface_row", lambda: _surface_rows(ctx))
    a = ctx.appearance[position[ctx.nearest[w]]]
    return np.c_[a, a - ctx.appearance_mean]


def _surface_rows(ctx: VoxelContext) -> np.ndarray:
    rows = np.full(ctx.n ** 3, -1, dtype=np.int64)
    rows[ctx.surface_idx] = np.arange(len(ctx.surface_idx))
    return rows


@register_group("descriptors")
def descriptors(ctx: VoxelContext, w: np.ndarray) -> np.ndarray:
    if ctx.descriptors is None:
        raise ValueError("the 'descriptors' group needs the object descriptors")
    return np.repeat(ctx.descriptors[None], len(w), axis=0)


def _chord_lengths(ctx: VoxelContext) -> list:
    """For each axis: length (in voxels) of the solid run through every voxel."""
    chords = []
    for axis in range(3):
        others = [a for a in range(3) if a != axis]
        structure = (np.indices((3, 3, 3))[others] == 1).all(axis=0)
        labels, _ = ndimage.label(ctx.solid, structure=structure)
        counts = np.bincount(labels.ravel())
        chords.append((counts[labels] * ctx.solid).ravel())
    return chords


@register_group("context")
def context(ctx: VoxelContext, w: np.ndarray) -> np.ndarray:
    p = ctx.pitch

    def volumes():
        solid_f = ctx.solid.astype(np.float32)
        return {
            "chords": _chord_lengths(ctx),
            "fill5": _box_mean(solid_f, 5).ravel(),
            "fill11": _box_mean(solid_f, 11).ravel(),
            "depth5": _box_mean(ctx.depth.astype(np.float32), 5).ravel(),
        }

    v = ctx.cached("context", volumes)
    chords = np.array([c[w] * p for c in v["chords"]]).T
    ordered = np.sort(chords, axis=1)
    shortest = ordered[:, 0]
    return np.c_[chords, shortest, np.log(shortest + 1e-4), shortest / (ctx.n * p),
                 shortest / np.maximum(ordered[:, 2], 1e-6), v["fill5"][w], v["fill11"][w], v["depth5"][w] * p]


@register_group("multiscale")
def multiscale(ctx: VoxelContext, w: np.ndarray) -> np.ndarray:
    p = ctx.pitch

    def volumes():
        solid_f = ctx.solid.astype(np.float32)
        depth = ctx.depth.astype(np.float32)
        occupied = np.argwhere(ctx.solid).astype(np.float32)
        centroid = occupied.mean(axis=0)
        gyration = np.sqrt(((occupied - centroid) ** 2).sum(axis=1).mean())
        areas = [ctx.solid.sum(axis=tuple(a for a in range(3) if a != axis)).astype(np.float32) for axis in range(3)]
        return {
            "fill21": _box_mean(solid_f, 21).ravel(),
            "fill31": _box_mean(solid_f, 31).ravel(),
            "depth11": _box_mean(depth, 11).ravel(),
            "depth21": _box_mean(depth, 21).ravel(),
            "depth_ratio": (depth / np.maximum(ndimage.maximum_filter(depth, 11), 1e-6)).ravel(),
            "centroid": centroid,
            "gyration": gyration,
            "areas": areas,
        }

    v = ctx.cached("multiscale", volumes)
    xyz = ctx.xyz(w)
    rc = (xyz - v["centroid"]) / v["gyration"]
    columns = [v["fill21"][w], v["fill31"][w], v["depth11"][w] * p, v["depth21"][w] * p,
               rc[:, 0], rc[:, 1], rc[:, 2], np.linalg.norm(rc, axis=1), v["depth_ratio"][w]]
    for axis in range(3):
        area = v["areas"][axis]
        columns.append(area[xyz[:, axis].astype(int)] / area.max())
    return np.stack(columns, axis=1)


def group_features(ctx: VoxelContext, groups: Sequence[str], w: np.ndarray | None = None) -> dict:
    """Compute the requested groups: ``{name: (len(w), k) float32}``.

    ``w`` defaults to every voxel of the solid.
    """
    w = ctx.w_all if w is None else np.asarray(w)
    out = {}
    for name in groups:
        if name not in FEATURE_GROUPS:
            raise KeyError(f"unknown feature group '{name}'; registered: {sorted(FEATURE_GROUPS)}")
        out[name] = np.asarray(FEATURE_GROUPS[name](ctx, w), dtype=np.float32)
    return out


def feature_matrix(ctx: VoxelContext, groups: Sequence[str], w: np.ndarray | None = None) -> np.ndarray:
    """Concatenated features of the requested groups, in the given order."""
    parts = group_features(ctx, groups, w)
    return np.hstack([parts[name] for name in groups])


def sample_voxels(ctx: VoxelContext, n_voxels: int, seed: int, object_id) -> np.ndarray:
    """Fixed random sample of solid voxels for training the tree field.

    The generator is seeded with ``[seed, object number]`` so the sample of an
    object does not depend on the fold or on the other objects. Non-numeric
    identifiers are hashed (CRC-32).
    """
    import zlib

    try:
        key = int(object_id)
    except (TypeError, ValueError):
        key = zlib.crc32(str(object_id).encode())
    return np.random.default_rng([seed, key]).permutation(ctx.w_all)[:n_voxels]
