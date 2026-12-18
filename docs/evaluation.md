# Evaluation

## Roles of the objects

- **Development objects** (folds 0–2): every design decision, three-fold
  out-of-fold predictions, calibration of the conformal sets.
- **Confirmation objects** (folds 3–4): scored once with models trained on
  the development objects only.

One object is one sample everywhere: voxels, views and seeds of an object
never cross folds. Near-duplicate objects share a fold.

The confirmation objects are independent of the decisions of the final
study, but earlier iterations of the project were evaluated on them: there
is no untouched hold-out.

## What is scored against what

| Output | Reference | Datasets |
|---|---|---|
| density field, centre of mass, inertia | XDen-1K X-ray **reconstruction** registered to the mesh grid (two views, one value per part; not a measured density) | XDen-1K |
| mass | XDen-1K: integral of the reconstruction (not weighed); ALLSIDES, YCB: weighed | all three |

## Measures (`prism/evaluation/metrics.py`)

All field measures compare unit-mass distributions on the filled solid Ω.

| Key | Definition |
|---|---|
| `com_pct` | ‖c − c_ref‖ in % of the bounding-box diagonal (**primary**) |
| `com_mm` | the same in millimetres |
| `inertia_log` | mean \|ln\| ratio of the three principal moments of I/m (**primary**) |
| `inertia_frobenius` | ‖I/m − I_ref/m_ref‖_F / ‖I_ref/m_ref‖_F |
| `inertia_diagonal` | mean relative error of the diagonal of I/m |
| `axis_deg` | angle between predicted and reference minor principal axes (meaningful for elongated objects only) |
| `l1` | Σ\|q − q_ref\| ∈ [0, 2] = volume-weighted mean absolute error of the density relative to the object mean |
| `l2` | RMS error of the relative density over Ω |
| `l1_block` | `l1` after pooling to 4³-voxel blocks (tolerant to small misregistration) |
| `density_mae` | mean absolute density error in g/cm³, with the reference mass |
| `density_mae_pred_mass` | the same with the predicted mass |
| `inertia_abs_log` | mean \|ln\| ratio of the principal moments of I in kg·m², with the predicted mass |

Mass (`mass_statistics`, inputs in ln kg): MAE and RMSE in grams, MAPE,
median / P90 / P95 absolute percentage error, `alde` = mean \|ln(m̂/m)\|,
share of objects within a factor 1.25 / 1.5 / 2, mean log bias.

## Baseline

The **uniform solid** (same density in every voxel of Ω) is always scored.
It is the natural reference for the centre of mass and inertia: it is what a
simulator assumes when no density field is known. `scripts/evaluate.py
--baseline DIR` adds a paired comparison against any other set of stored
predictions.

## Statistics (`prism/evaluation/statistics.py`)

- paired **sign-flip test** on per-object differences (20 000 random sign
  assignments, two-sided);
- percentile **bootstrap** 95 % interval of the mean (10 000 resamples of
  objects);
- **Holm** correction over the two primary measures;
- relative change = difference of the means in % of the baseline mean.

Parameters are in `configs/evaluation_configs/protocol.yaml`.

## Protocol of `scripts/reproduce_results.py`

1. Mass: three-fold out-of-fold on the development objects (calibration),
   hold-out (fit on development, predict confirmation) and five-fold
   cross-fit over all objects (descriptive).
2. Field: for each development fold, the ensemble members are trained on the
   two other folds and predict the held-out objects; then they are trained
   on all development objects and predict the confirmation objects.
3. Scores of the uniform solid, each member and the combined field, on both
   parts; paired comparisons of the combined field against the uniform solid
   and against each member.
4. Confirmation scores by strata of the reference centre-of-mass offset
   (distance between the reference centre of mass and that of the uniform
   solid): the learned field matters for off-centre objects.
5. Conformal radii from the development errors, coverage on the confirmation
   objects.

Outputs: `results.json`, `per_object_development.csv`,
`per_object_confirmation.csv`, `mass_predictions.csv`.

## Reading the numbers

- A better `l1` does not imply a better centre of mass or inertia: they
  depend on the low spatial frequencies of the field, `l1` mostly on fine
  structure. Judge the field by `com_pct` and `inertia_log`.
- `inertia_log` and `com_pct` do not depend on the mass model;
  `inertia_abs_log` and `density_mae_pred_mass` do and are dominated by the
  mass error.
- Errors are relative to a reconstruction. Objects with a low registration
  IoU have a less reliable reference.
