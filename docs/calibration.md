# Calibration and uncertainty

PRISM reports split-conformal sets with a nominal coverage of 90 %
(`calibration.coverage` in the configuration). They are calibrated on the
**out-of-fold errors of the development objects**: errors of models that did
not see the object. The confirmation objects are used only to check the
coverage.

| Quantity | Score of an object | Set |
|---|---|---|
| mass | \|ln(m̂ / m_ref)\| | interval [m̂ / f, m̂ · f], one factor `f` per dataset |
| centre of mass | ‖ĉ − c_ref‖ in % of the bounding-box diagonal | ball around ĉ of radius r · diagonal |
| inertia | mean \|ln\| ratio of the principal moments of I/m | bound on that log ratio |

Implementation: `prism/calibration/conformal.py`.

- `MassInterval` uses the finite-sample quantile level
  `coverage · (1 + 1/n)` (capped at 1), separately for each dataset, because
  the error distributions of the datasets differ.
- `ErrorRadius` uses the plain empirical quantile of the development errors
  of the *combined* field, as in the reported experiments.

`scripts/reproduce_results.py` writes `development/calibration.json`;
`scripts/predict.py` picks it up from the checkpoint directory and adds, per
object, `mass_interval_kg`, `com_radius_m` and `inertia_log_ratio_bound` to
the JSON output.

## What the sets mean

- The guarantee is **marginal**: on average over objects exchangeable with
  the calibration objects, about 90 % of the references fall inside the set.
  It is not a per-object guarantee, and it does not hold for objects from a
  different distribution (other categories, scales, capture conditions).
- The centre-of-mass and inertia sets cover the **reconstructed** reference
  of XDen-1K, not a measured centre of mass or inertia.
- The radius is the same for every object (in relative units). It does not
  tell which objects are harder.

## Per-voxel intervals (diagnostic)

`TreeField(loss="quantile", quantile=0.1 / 0.9)` gives per-voxel 10 % and
90 % quantile models of the relative density; `widen_quantile_interval`
computes the constant by which the interval must be widened to reach the
nominal coverage on held-out voxels (conformalised quantile regression).
This is a diagnostic of how uncertain the field is, not part of the
predicted outputs, and `scripts/predict.py` does not write it.
