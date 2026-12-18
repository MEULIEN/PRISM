"""Error measures for the density field, centre of mass, inertia and mass.

Field, CoM and inertia are scored against a *reference* built from the
XDen-1K X-ray reconstruction registered to the mesh grid (see
``prism.preprocessing.registration``). The reference is a reconstruction
with one density value per part, not a direct density measurement.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from ..density.field import unit_field
from ..physical_properties.moments import moments

PRIMARY_METRICS = ("com_pct", "inertia_log")
FIELD_METRICS = ("com_pct", "inertia_log", "l1", "density_mae", "l2", "l1_block", "com_mm",
                 "inertia_frobenius", "inertia_diagonal", "axis_deg")


def build_reference(grid: dict, reference: dict) -> dict:
    """Assemble the scoring reference of one object.

    Parameters
    ----------
    grid : dict with ``solid``, ``pitch``, ``origin``, ``extents`` (voxel grid file)
    reference : dict with ``rho`` (kg/m^3 on the grid), ``mass_kg``, ``com``
        (mesh frame), ``inertia`` (about the CoM) and ``iou`` (registration quality)

    Returns
    -------
    dict with
        solid     filled solid (integration domain)
        rho       reference density restricted to the solid, kg/m^3
        unit      reference unit-mass field
        pitch     voxel edge, m
        mass      reference mass, kg (integral of the full-resolution reconstruction)
        com       reference CoM in the grid frame, m
        inertia   reference inertia per unit mass, m^2
        diagonal  bounding-box diagonal, m
        uniform_com   CoM of the homogeneous solid (grid frame)
        offset_pct    distance between ``com`` and ``uniform_com`` in % of the diagonal
        iou       registration IoU between the X-ray occupancy and the mesh solid
    """
    solid = ndimage.binary_fill_holes(np.asarray(grid["solid"]))
    pitch = float(grid["pitch"])
    diagonal = float(np.linalg.norm(grid["extents"]))
    _, uniform_com, _ = moments(solid.astype(float), pitch)
    rho = np.asarray(reference["rho"]).astype(np.float64) * solid
    mass = float(reference["mass_kg"])
    com = np.asarray(reference["com"], dtype=np.float64) - np.asarray(grid["origin"], dtype=np.float64)
    return {
        "solid": solid,
        "rho": rho.astype(np.float32),
        "unit": (rho / rho.sum()).astype(np.float32),
        "pitch": pitch,
        "mass": mass,
        "com": com,
        "inertia": np.asarray(reference["inertia"], dtype=np.float64) / mass,
        "diagonal": diagonal,
        "uniform_com": uniform_com,
        "offset_pct": float(np.linalg.norm(com - uniform_com) / diagonal * 100.0),
        "iou": float(reference["iou"]),
    }


def _block_sum(volume: np.ndarray, block: int = 4) -> np.ndarray:
    n = volume.shape[0] // block
    return volume.reshape(n, block, n, block, n, block).sum(axis=(1, 3, 5))


def field_metrics(field: np.ndarray, ref: dict, mass_pred: float | None = None) -> dict:
    """All field / CoM / inertia measures of one predicted field.

    ``field`` is any non-negative volume; it is normalised to unit mass on the
    reference solid first.

    Returned keys
    -------------
    com_pct            CoM displacement in % of the bounding-box diagonal
    com_mm             CoM displacement in millimetres
    inertia_log        mean |ln ratio| of the principal moments of I/m
    inertia_frobenius  relative Frobenius error of the tensor I/m
    inertia_diagonal   mean relative error of the diagonal of I/m
    axis_deg           angle between predicted and reference minor principal axes
    l1                 sum |q - q_ref| (0..2): volume-weighted mean absolute error
                       of the density relative to the object mean
    l2                 RMS error of the relative density over the solid
    l1_block           l1 after pooling to 4^3-voxel blocks
    density_mae        mean absolute density error in g/cm^3 with the reference mass
    With ``mass_pred`` (kg):
    density_mae_pred_mass   the same with the predicted mass
    inertia_abs_log         mean |ln ratio| of the principal moments of I (kg m^2)
    """
    solid = ref["solid"]
    q = unit_field(field, solid)
    q_ref = ref["unit"].astype(np.float64)
    mass, com, inertia = moments(q, ref["pitch"])
    inertia = inertia / mass
    values, vectors = np.linalg.eigh(inertia)
    values_ref, vectors_ref = np.linalg.eigh(ref["inertia"])
    log_ratio = np.abs(np.log(values / values_ref))
    n_solid = solid.sum()
    voxel_volume = ref["pitch"] ** 3
    com_error = float(np.linalg.norm(com - ref["com"]))
    cos_axis = min(1.0, abs(float(vectors[:, 0] @ vectors_ref[:, 0])))
    out = {
        "com_pct": com_error / ref["diagonal"] * 100.0,
        "com_mm": com_error * 1000.0,
        "inertia_log": float(log_ratio.mean()),
        "l1": float(np.abs(q - ref["unit"]).sum()),
        "l2": float(np.sqrt((((q - q_ref) * n_solid)[solid] ** 2).mean())),
        "l1_block": float(np.abs(_block_sum(q) - _block_sum(q_ref)).sum()),
        "density_mae": float(np.abs(q * ref["mass"] / voxel_volume - ref["rho"])[solid].mean() / 1000.0),
        "inertia_frobenius": float(np.linalg.norm(inertia - ref["inertia"]) / np.linalg.norm(ref["inertia"])),
        "inertia_diagonal": float(np.mean(np.abs(np.diag(inertia) - np.diag(ref["inertia"])) / np.diag(ref["inertia"]))),
        "axis_deg": float(np.degrees(np.arccos(cos_axis))),
    }
    if mass_pred is not None:
        out["density_mae_pred_mass"] = float(
            np.abs(q * mass_pred / voxel_volume - ref["rho"])[solid].mean() / 1000.0)
        out["inertia_abs_log"] = float(np.abs(np.log(values * mass_pred / (values_ref * ref["mass"]))).mean())
    return out


def score_fields(fields: dict, references: dict, ids, mass_pred: dict | None = None) -> dict:
    """Score several objects: ``{metric: array over ids}``."""
    rows = [field_metrics(fields[i], references[i], None if mass_pred is None else mass_pred[i]) for i in ids]
    return {key: np.array([row[key] for row in rows]) for key in rows[0]}


def mass_statistics(pred_ln, true_ln) -> dict:
    """Mass error statistics from natural logs of the mass in kilograms.

    MAE and RMSE are in grams, percentage errors in percent, ``alde`` is the
    mean absolute log error ``mean |ln(m_pred / m_true)|``, ``within_x`` the
    share (in %) of objects predicted within a factor ``x``.
    """
    pred_ln = np.asarray(pred_ln, dtype=float)
    true_ln = np.asarray(true_ln, dtype=float)
    err = pred_ln - true_ln
    ape = 100.0 * np.abs(np.expm1(err))
    abs_err = np.abs(err)
    grams = 1000.0 * (np.exp(pred_ln) - np.exp(true_ln))
    return {
        "n": int(len(err)),
        "mae_g": float(np.abs(grams).mean()),
        "rmse_g": float(np.sqrt((grams ** 2).mean())),
        "mape": float(ape.mean()),
        "median_ape": float(np.median(ape)),
        "p90_ape": float(np.quantile(ape, 0.9)),
        "p95_ape": float(np.quantile(ape, 0.95)),
        "max_ape": float(ape.max()),
        "alde": float(abs_err.mean()),
        "median_ale": float(np.median(abs_err)),
        "within_1.25": float((abs_err <= np.log(1.25)).mean() * 100.0),
        "within_1.5": float((abs_err <= np.log(1.5)).mean() * 100.0),
        "within_2": float((abs_err <= np.log(2.0)).mean() * 100.0),
        "bias_ln": float(err.mean()),
    }


def summarise(values) -> dict:
    """Mean, median and upper quantiles of a per-object error."""
    v = np.asarray(values, dtype=float)
    return {
        "n": int(len(v)),
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "p90": float(np.quantile(v, 0.9)),
        "p95": float(np.quantile(v, 0.95)),
        "max": float(v.max()),
    }
