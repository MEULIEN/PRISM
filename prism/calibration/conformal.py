"""Split-conformal sets for the predicted quantities.

All sets are calibrated on errors of objects that the scored model did not
see (out-of-fold errors of the development objects):

* mass      interval ``[m / f, m * f]`` with ``ln f`` the conformal quantile of
            ``|ln(m_pred / m_ref)|``, one quantile per dataset;
* CoM       ball around the predicted centre of mass whose radius is the
            quantile of the CoM error (in % of the bounding-box diagonal);
* inertia   bound on the mean |ln ratio| of the principal moments of I/m;
* voxels    (diagnostic) constant widening of per-voxel quantile predictions.
"""
from __future__ import annotations

import numpy as np


def conformal_quantile(scores, coverage: float = 0.9, finite_sample: bool = True) -> float:
    """Quantile of calibration scores that gives the requested coverage.

    With ``finite_sample`` the level is ``coverage * (1 + 1/n)`` (capped at 1),
    the usual split-conformal correction; without it the plain empirical
    quantile is returned.
    """
    scores = np.asarray(scores, dtype=float)
    level = min(1.0, coverage * (1.0 + 1.0 / len(scores))) if finite_sample else coverage
    return float(np.quantile(scores, level))


def empirical_coverage(scores, radius: float) -> float:
    """Share of objects whose score is within the calibrated radius."""
    return float((np.asarray(scores, dtype=float) <= radius).mean())


class MassInterval:
    """Multiplicative split-conformal interval for the mass, one factor per dataset."""

    def __init__(self, coverage: float = 0.9):
        self.coverage = coverage
        self.log_factor: dict[str, float] = {}

    def fit(self, pred_ln, true_ln, datasets) -> "MassInterval":
        """Calibrate on out-of-fold predictions (natural logs of kilograms)."""
        residual = np.abs(np.asarray(pred_ln, dtype=float) - np.asarray(true_ln, dtype=float))
        datasets = np.asarray(datasets)
        for name in np.unique(datasets):
            self.log_factor[str(name)] = conformal_quantile(residual[datasets == name], self.coverage)
        return self

    def interval(self, pred_ln: float, dataset: str):
        """Lower and upper mass bound in kilograms."""
        half = self.log_factor[dataset]
        return float(np.exp(pred_ln - half)), float(np.exp(pred_ln + half))

    def coverage_on(self, pred_ln, true_ln, datasets) -> dict:
        """Empirical coverage per dataset on new objects."""
        residual = np.abs(np.asarray(pred_ln, dtype=float) - np.asarray(true_ln, dtype=float))
        datasets = np.asarray(datasets)
        return {name: empirical_coverage(residual[datasets == name], half)
                for name, half in self.log_factor.items() if (datasets == name).any()}

    def to_dict(self) -> dict:
        return {"coverage": self.coverage, "log_factor": dict(self.log_factor)}

    @classmethod
    def from_dict(cls, data: dict) -> "MassInterval":
        obj = cls(data["coverage"])
        obj.log_factor = {k: float(v) for k, v in data["log_factor"].items()}
        return obj


class ErrorRadius:
    """Conformal bound on a scalar error (CoM ball radius, inertia log-ratio bound).

    The plain empirical quantile of the calibration errors is used, as in the
    reported experiments (``finite_sample=False``).
    """

    def __init__(self, coverage: float = 0.9, finite_sample: bool = False):
        self.coverage = coverage
        self.finite_sample = finite_sample
        self.radius = float("nan")

    def fit(self, calibration_errors) -> "ErrorRadius":
        self.radius = conformal_quantile(calibration_errors, self.coverage, self.finite_sample)
        return self

    def coverage_on(self, errors) -> float:
        return empirical_coverage(errors, self.radius)

    def to_dict(self) -> dict:
        return {"coverage": self.coverage, "finite_sample": self.finite_sample, "radius": self.radius}

    @classmethod
    def from_dict(cls, data: dict) -> "ErrorRadius":
        obj = cls(data["coverage"], data.get("finite_sample", False))
        obj.radius = float(data["radius"])
        return obj


def widen_quantile_interval(lower, upper, target, coverage: float = 0.8) -> float:
    """Conformalised quantile regression: constant ``c`` such that
    ``[lower - c, upper + c]`` reaches the requested coverage on calibration data.

    The score of a sample is ``max(lower - y, y - upper)`` (negative inside
    the interval); ``c`` is its ``coverage`` quantile and may be negative.
    """
    lower, upper, target = (np.asarray(a, dtype=float) for a in (lower, upper, target))
    score = np.maximum(lower - target, target - upper)
    return float(np.quantile(score, coverage))
