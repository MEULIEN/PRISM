"""Unit-mass density fields and their combination.

A *unit-mass field* ``q`` is a non-negative volume that is zero outside the
filled solid and sums to one. The absolute density follows from the
predicted mass: ``rho = mass * q / voxel volume``.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

EPS = 1e-12


def unit_field(values: np.ndarray, solid: np.ndarray) -> np.ndarray:
    """Clip to non-negative values, mask by the solid and normalise to sum 1."""
    q = np.maximum(np.asarray(values, dtype=np.float64), 0.0) * solid
    total = q.sum()
    if total <= 0:
        raise ValueError("the field is zero everywhere on the solid")
    return q / total


def uniform_field(solid: np.ndarray) -> np.ndarray:
    """Homogeneous object: the same density in every voxel of the solid."""
    return unit_field(np.ones(solid.shape), solid)


def mean_field(fields: Iterable[np.ndarray]) -> np.ndarray:
    """Arithmetic mean of several fields (used to average the seeds of one model)."""
    fields = [np.asarray(f, dtype=np.float64) for f in fields]
    return np.mean(fields, axis=0)


def geometric_mean(fields: Iterable[np.ndarray], eps: float = EPS) -> np.ndarray:
    """Voxel-wise geometric mean of several fields (not normalised).

    Each field is floored at ``eps`` first, so that a zero in one member does
    not erase the others outside its support.
    """
    fields = [np.maximum(np.asarray(f, dtype=np.float64), eps) for f in fields]
    if len(fields) == 2:
        return np.sqrt(fields[0] * fields[1])
    return np.exp(np.mean([np.log(f) for f in fields], axis=0))


def hybrid_field(member_fields: Iterable[np.ndarray], solid: np.ndarray) -> np.ndarray:
    """Hybrid field: geometric mean of the member fields, unit mass on the solid."""
    return unit_field(geometric_mean(member_fields), solid)


def relative_density(q: np.ndarray, solid: np.ndarray) -> np.ndarray:
    """Density divided by the mean density of the object (1 for a homogeneous object)."""
    return np.asarray(q, dtype=np.float64) * solid.sum()
