# Reproducibility

## Environment

Python 3.12.3; package versions in `requirements.txt` (torch 2.5.1 built for
CUDA 12.4, PyOpenGL 3.1.9 with pyrender 0.1.45). The experiments ran on one
16 GB GPU and used two CPU threads for the tree models.

## Seeds and determinism

| Component | Randomness | Reproducible? |
|---|---|---|
| voxel grid | surface sampling, seed 0 | yes, bit-exact |
| descriptors | surface sampling, seed 0 | yes |
| PCA of lifted features | sample of surface voxels and randomised SVD, seed 0 | yes, up to float16 rounding |
| registration | vertex subsample for the purity score, seeded by the object id | yes |
| tree field | `random_state = seed`; training voxels drawn with `default_rng([seed, object id])` | yes, bit-exact on the same features |
| neural field | `torch.manual_seed(100 · seed + tag)` (tag = held-out development fold, or 9 for all development objects); object order `default_rng(seed)` | seeded; **GPU training is not bit-reproducible** (CPU determinism not checked) |
| mass model | inner folds `default_rng(0)`; depends on the row order (datasets in configuration order, ids in split order) | yes |
| rendering | none, but depends on the OpenGL driver | pixel-level differences between drivers |
| image encoders | none (SigLIP in half precision on GPU; DINOv3 in single precision, half precision produced NaNs) | small numerical differences between GPUs |

Seeds 0, 1 and 2 are used for both field members; their fields are averaged.

## Split

`configs/splits/object_folds.json` is the exact split file of the
experiments (SHA-256 in `docs/datasets.md`).

## Verification of this code base

This repository is a rewrite of the experiment code. The following checks
compared it numerically with the original code and its stored results
(XDen-1K development objects only):

| Component | Check | Result |
|---|---|---|
| per-voxel features, all five groups | 5 objects, all solid voxels and the sampled training voxels | identical (max abs difference 0) |
| moments, field / centre-of-mass / inertia metrics | 5 objects, 12 metrics | identical |
| voxel grid, 28 descriptors | 3 objects, recomputed from the meshes | identical |
| X-ray registration | 3 objects, recomputed from the raw volumes | same transform, density grid, mass and centre of mass; inertia within 3·10⁻¹⁴ relative; the purity score differs in the third decimal (different vertex subsample) |
| appearance PCA (128) | refitted on the lifted features of the 499 development objects, 4 objects compared | 99.7–99.8 % of the float16 entries identical, the others differ by one float16 step |
| tree field | refitted for fold 1 (seeds 0, 1, 2) and compared with the stored out-of-fold field of object 781 | identical |
| neural field | forward pass of the stored fold-1 weights (seeds 0, 1, 2) on object 781 | max abs difference 3·10⁻¹⁰ (field values up to 9·10⁻⁴) |
| hybrid field | three seeds of both members, object 781, against the stored out-of-fold hybrid field | max abs difference 1.3·10⁻¹⁰, L1 4·10⁻⁸ |
| mass model | fitted on 425 development objects, 213 predictions | max abs difference 9·10⁻¹⁶ in ln mass |
| `prepare_data.py`, XDen-1K, stages convert → grid → descriptors → reference | 2 objects from the raw files | identical grids, descriptors, scale, reference density and mass |
| `prepare_data.py`, YCB, stages convert → grid → descriptors | 2 objects from the raw files | identical grids and descriptors |
| ALLSIDES conversion and mass read-out | 2 objects (one `lod01`, one `lod04`) | identical grids and descriptors, same mass |

Not verified by execution in this repository (the code is a direct port, but
these stages need a GPU or an OpenGL context and were not re-run):
rendering, the image encoders, the appearance lifting, training of the
neural field on the real data, and the complete `reproduce_results.py`
protocol on all objects. `train.py`, `predict.py`, `evaluate.py` and
`reproduce_results.py` were run end to end on a 20-object subset with
shortened training to check that they work together; the bundled example
runs the inference path with the real demonstration checkpoints.

The checks made on the packaged repository in a clean environment (and the
steps that could not be run there) are listed in
[../REPOSITORY_AUDIT.md](../REPOSITORY_AUDIT.md).

## Known differences from the original runs

- The registration draws the vertex subsample of the purity score with a
  per-object seed; the original code used one generator for the whole
  dataset. The score decides between candidate registrations, so the chosen
  registration can differ for an object whose candidates are nearly tied
  (none of the three objects checked).
- The registration candidate derived from axis alignment is called `axes`.
- Input normalisation of the neural field is stored in the checkpoint.

## Cost

Measured: one tree-field seed on 324 000 voxels × 316 features takes about
2.5 minutes with two CPU threads; the PCA fit takes about 15 seconds once
the lifted features are on disk; voxelisation, descriptors and registration
take about 1, 0.5 and 2.5 seconds per object. Not measured here: rendering,
image features and neural-field training.
