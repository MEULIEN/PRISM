# Final protocol

This file states how the reported results were obtained. The measures are defined in [../docs/evaluation.md](../docs/evaluation.md).

## Data

| Dataset | Unique objects | Reference | Used for |
|---|---|---|---|
| XDen-1K | 835 (objects with complete inputs) | density volume reconstructed from two X-ray views, one value per part; mass = integral of that volume | density distribution, centre of mass, inertia, mass |
| ALLSIDES (simready-scanned-objects and ALLSIDES-Dataset-Sample) | 181 | weighed mass | mass |
| YCB | 48 | weighed mass | mass |

The XDen-1K density volumes are reconstructions, not direct physical measurements; agreement with them is not agreement with measured density.
None of the datasets provides a verified material annotation.

## Split

Object-level, five folds per dataset, near-duplicate objects kept in the same fold (`configs/splits/object_folds.json`).

- Development folds 0–2 (XDen-1K: 499 objects): every design decision, out-of-fold predictions, conformal calibration.
- Confirmation folds 3–4 (XDen-1K: 336 objects): scored once for the selection of the density model, with all fitting restricted to the development folds.
- Mass is reported as a five-fold cross-fit over all objects and, as confirmation, on folds 3–4 with fitting restricted to folds 0–2.

No object is untouched by earlier iterations of the project. The confirmation objects are independent of the decisions reported here; they were not seen for the first time.

## Models and seeds

The density model is the average of seeds 0, 1 and 2 of each member; no single seed is selected. The mass model is deterministic.

## Statistics

One object is one sample. Differences between two systems on the same objects are tested with a paired sign-flip permutation test (20 000 permutations);
families of confirmatory tests are corrected with Holm's procedure; intervals are 95 % bootstrap intervals over objects.

## Decision rules

- Density model (confirmation): a candidate replaces the earlier field if at least one of its two tests (centre of mass, inertia) has a Holm-adjusted p below 0.05 and neither measure is significantly worse.
- Final pass (development): a candidate replaces the frozen system only if it lowers the centre-of-mass or the inertia error with p < 0.05, with the same sign in at least two of three seeds,
  in the complete system. Otherwise the frozen system is kept and the confirmation objects are not scored again.
- Experiments that use the X-ray reference of the evaluated object (true parts, density class of a part, per-object contrast) are analytical upper bounds. They are marked "oracle" and are never candidates.

## Scope of this repository

The repository contains the final pipeline. The code of the rejected experiments, including the material study (region proposals, vision-language queries, oracle inputs),
is not included; their protocol and results are recorded in `final_experiment_registry.csv` and `final_results_summary.md`.
