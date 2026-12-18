# PRISM — physical properties of objects from a 3-D mesh and images

## 1. What PRISM does

PRISM takes one rigid object, given as a textured triangle mesh in metres
(and optionally a photograph), and predicts how its mass is distributed
inside it. Simulators and robot planners usually assume a homogeneous solid
of a guessed density, which gives a wrong centre of mass and a wrong inertia
tensor for every object that is not uniform (a hammer, a bottle with a cap).
PRISM learns the mass distribution from data instead.

The supervision for the interior comes from XDen-1K, a dataset of objects
scanned with two X-ray views. Its density volumes are *reconstructions with
one density value per part*, not direct density measurements. Weighed masses
come from two further datasets (ALLSIDES and YCB).

This repository contains the final pipeline only: pre-processing, models,
training, inference, evaluation, visualisation, tests and documentation. It
contains no dataset, no pretrained image encoder and not the final trained
models (see [section 12](#12-model-weights)).

## 2. Physical properties estimated

| Output | Unit | Definition |
|---|---|---|
| mass | kg | pooled regression model |
| internal density field | kg/m³ on a 64³ voxel grid | ρ = m · q / voxel volume, with q a unit-mass field on the filled solid |
| centre of mass | m, mesh frame | c = Σ q(x) x |
| inertia tensor | kg·m², about the centre of mass, mesh axes | I = m Σ q(x) (‖r‖² 1 − r rᵀ), r = x − c |

Split-conformal sets (nominal coverage 90 %) for the mass, the centre of mass
and the inertia are added when a calibration file is present
([docs/calibration.md](docs/calibration.md)).

## 3. Final architecture

```
textured mesh (metres) ──┬─► 64³ voxel grid (filled solid, surface)  ──► 28 object descriptors
                         ├─► 10 rendered views ─► SigLIP + DINOv3 ──┬─► global image embedding (2176-d)
photograph (optional) ───┘                                          └─► DINOv3 patch features lifted to the
                                                                        surface voxels (z-buffer) ─► PCA (128)

mass model      ln m = ln V_filled + ridge(descriptors, dataset) + ridge(image embedding)
density field   per-voxel features (316-d) ─┬─► tree field   (gradient-boosted trees, 3 seeds)
                                            └─► neural field (MLP trained through CoM / inertia losses, 3 seeds)
                hybrid field  q ∝ sqrt(q_tree · q_neural), unit mass on the filled solid
physics         ρ = m · q / voxel volume ;  mass, centre of mass, inertia tensor = sums over the grid
calibration     split-conformal sets from out-of-fold errors
```

- The field model is **selected on physical accuracy** (centre of mass and
  inertia), not on a voxel-wise density score.
- The **hybrid field** is the voxel-wise geometric mean of a tree member
  (histogram gradient boosting) and a neural member (MLP trained through the
  differentiable centre-of-mass and inertia integrals), three seeds each.
- The field is a **unit-mass distribution**; the mass comes from a separate
  two-stage ridge model. Mass, centre of mass and inertia are consistent by
  construction (same field, exact sums, non-negative density, no mass outside
  the solid).
- The X-ray reconstructions are **registered** to the mesh frame; the
  registration IoU of an object is its training weight.

Details: [docs/architecture.md](docs/architecture.md) (modules, how to add a
feature group or an ensemble member) and
[docs/methodology.md](docs/methodology.md) (features, models, losses).

## 4. Repository structure

```
configs/
  final_pipeline.yaml            the pipeline: inputs, feature groups, ensemble members, mass model
  dataset_configs/               one file per dataset (+ YCB mass table)
  evaluation_configs/            statistics and strata of the evaluation protocol
  splits/object_folds.json       object-level five-fold split of the three datasets
prism/
  data/                          object store, splits, NIfTI reader, dataset converters
  preprocessing/                 voxel grid, descriptors, views, rendering, encoders, lifting, PCA, registration
  density/                       per-voxel feature groups, unit-mass fields, hybrid combination
  models/                        mass model, tree field, neural field
  physical_properties/           mass, centre of mass, inertia tensor from a field
  calibration/                   split-conformal sets
  evaluation/                    metrics, paired statistics
  pipeline.py, experiment.py     assembly of the ensemble, helpers of the scripts
scripts/                         prepare_data.py, train.py, predict.py, visualize_density.py, evaluate.py,
                                 reproduce_results.py
examples/                        dataset-free example, one pre-processed XDen-1K object, demonstration checkpoints
tests/                           unit tests with closed-form ground truth
experiments/                     registry of the final experiments, protocol, results summary
figures/selected_reproducible_results/   figures of the reported results (static copies)
docs/                            architecture, methodology, datasets, evaluation, calibration, reproducibility
REPOSITORY_AUDIT.md              what was checked in this repository, and what was not
```

## 5. Hardware and software requirements

- Linux, Python 3.12 (the version used; `pyproject.toml` allows 3.10+, not tested).
- Tests, both examples, inference with existing checkpoints, the mass model,
  the tree field, evaluation and visualisation run on **CPU**. Fitting one
  tree-field seed on 324 000 voxels × 316 features took about 2.5 minutes
  with two CPU threads.
- The image encoders (pre-processing) and the training of the neural field
  are meant for a **CUDA GPU**. The experiments used one 16 GB GPU with
  PyTorch 2.5.1 built for CUDA 12.4; training the neural field used about
  1.3 GB of GPU memory. Both also run on CPU, slowly.
- Rendering needs an EGL-capable OpenGL driver (headless, off-screen).
- Memory: training keeps the voxel features of all training objects in RAM
  (roughly 8 GB for the 499 development objects, estimated from the feature
  sizes); `scripts/reproduce_results.py` needs about 16 GB.
- Disk: about 16 GB (XDen-1K), 10 GB + 2 GB (ALLSIDES, filtered downloads)
  and 0.35 GB of archives (YCB) of raw data; the lifted DINOv3 features of XDen-1K take
  roughly 20 MB per object before the PCA.

## 6. External installations

Not installed by `pip install -r requirements.txt`:

| What | Needed for | How to get it |
|---|---|---|
| NVIDIA driver with CUDA 12.4 support | GPU training and image encoders | system installation; the PyTorch wheel brings its own CUDA runtime libraries |
| EGL-capable OpenGL driver (the experiments used the NVIDIA driver) | stage `render` of `scripts/prepare_data.py` | system packages |
| DINOv3 ViT-L/16 weights | stage `features` | Hugging Face, gated, see [section 12](#12-model-weights) |
| SigLIP so400m weights | stage `features` | Hugging Face, downloaded on first use |
| the three datasets | training, evaluation, reproduction | [section 9](#9-dataset-download) |

## 7. Python environment setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

## 8. Dependency installation

```bash
# CPU-only machine: install the CPU build of PyTorch first (skip this line for CUDA 12.4)
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install --upgrade PyOpenGL==3.1.9      # only for rendering, see below
pip install -e .                           # optional: makes `import prism` work from anywhere
python -m pytest -q                        # 59 tests, CPU only
```

`requirements.txt` pins the versions the code was run with:

| Group | Packages | Needed for |
|---|---|---|
| core | numpy, scipy, scikit-learn, joblib, trimesh, pillow, pyyaml, pytest | tests, mass model, tree field, physical properties, evaluation |
| neural field | torch 2.5.1 | training and inference of the hybrid field. On Linux the PyPI wheel is the CUDA 12.4 build; other CUDA versions: use the matching index, e.g. `--index-url https://download.pytorch.org/whl/cu121` |
| visualisation | matplotlib | `scripts/visualize_density.py` |
| image encoders | transformers, huggingface_hub, sentencepiece, protobuf | stage `features` (sentencepiece and protobuf are required by the SigLIP processor); huggingface_hub also downloads the datasets |
| rendering | pyrender (+ PyOpenGL 3.1.9) | stage `render` |
| ALLSIDES | usd-core | stage `convert` of ALLSIDES |

Notes:

- pyrender 0.1.45 declares `PyOpenGL==3.1.0`, whose EGL bindings fail on
  recent drivers. Upgrade PyOpenGL after installing the requirements, as
  shown above; pip then prints a dependency-conflict warning, which is
  expected.
- If you only run the tests, the examples and inference, the image-encoder,
  rendering and ALLSIDES packages can be left out.
- The scripts are run from the repository root and add it to `sys.path`
  themselves. `pip install -e .` must be an *editable* install: the package
  reads `configs/` from the repository.

## 9. Dataset download

Verified on 2026-12-18 (pages reachable, repositories public and not gated,
file listings checked against the split file):

| Dataset | Used for | Reference quantity | Source | Licence | Access |
|---|---|---|---|---|---|
| **XDen-1K** (835 objects used) | density field, centre of mass, inertia, mass | density: reconstruction from two-view X-ray scans, one value per part; mass: integral of that reconstruction (not weighed) | data <https://huggingface.co/datasets/zhangjxx/XDen-1K>, project page <https://xden-1k.github.io/>, paper <https://arxiv.org/abs/2512.10668> | CC-BY-4.0 | free download, 16.1 GB |
| **ALLSIDES** (181 objects used) | mass | weighed mass (USD metadata) | <https://huggingface.co/datasets/ALLSIDES/simready-scanned-objects> (150 objects, 47.5 GB; 81 used) and <https://huggingface.co/datasets/ALLSIDES/ALLSIDES-Dataset-Sample> (100 objects, folder `usda/`, 34.0 GB; all used) | CC-BY-4.0 | free download |
| **YCB** (48 objects used) | mass | weighed mass (Calli et al., IJRR 2017, Table 1) | <http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/> (data listing linked from the project site <https://www.ycbbenchmarks.com/object-models/>) | CC-BY-4.0 (stated on the data listing) | free download, 0.35 GB for the 48 archives |

The objects used are listed per dataset in
`configs/splits/object_folds.json`.

**Files required**

- XDen-1K: `metadata.json` and, per object, `dataset/<id>/{mesh.glb,
  ori_image.jpg, optimized_lac.nii.gz, dense_pc.ply, part_lac_density.json}`
  (15.6 GB). The X-ray scans `lat.nii.gz` and `pa.nii.gz` are not read.
- ALLSIDES: per object `simready_usd/<object>.usd` and
  `simready_usd/payloads/*_{base,meshes,physics}.usd` (weighed mass), the
  scan mesh `simready_usd/payloads/*_lod01.usd` (81 objects of
  simready-scanned-objects) or `*_lod04.usd` (100 objects of
  ALLSIDES-Dataset-Sample) and the matching
  `simready_usd/textures/*_{albedo,roughness,metallic}.png`. The `lod04`
  meshes exist only in ALLSIDES-Dataset-Sample; 31 of its objects are not
  in simready-scanned-objects at all.
- YCB: per object the Google-scanner 16k archive
  `data/google/<object>_google_16k.tgz`, which unpacks to
  `<object>/google_16k/{textured.obj, textured.mtl, texture_map.png,
  nontextured.ply}`. The dataset has no machine-readable mass file: the
  weighed masses are in `configs/dataset_configs/ycb_masses.json`
  (transcribed from the paper).

**Commands**

```bash
export PRISM_DATA=/path/to/prism_data        # any directory with enough space

python - <<'EOF'
import os
from huggingface_hub import snapshot_download

root = os.environ["PRISM_DATA"]
snapshot_download(
    repo_id="zhangjxx/XDen-1K", repo_type="dataset", local_dir=f"{root}/raw/xden1k",
    allow_patterns=["metadata.json", "dataset/*/mesh.glb", "dataset/*/ori_image.jpg",
                    "dataset/*/optimized_lac.nii.gz", "dataset/*/dense_pc.ply",
                    "dataset/*/part_lac_density.json"])
snapshot_download(
    repo_id="ALLSIDES/simready-scanned-objects", repo_type="dataset", local_dir=f"{root}/raw/allsides",
    allow_patterns=["*/simready_usd/*.usd", "*_lod01_albedo.png", "*_lod01_roughness.png", "*_lod01_metallic.png"],
    ignore_patterns=["*_lod00.usd"])
snapshot_download(
    repo_id="ALLSIDES/ALLSIDES-Dataset-Sample", repo_type="dataset", local_dir=f"{root}/raw/allsides_sample",
    allow_patterns=["usda/*/simready_usd/*.usd", "usda/*_lod04_albedo.png", "usda/*_lod04_roughness.png",
                    "usda/*_lod04_metallic.png"],
    ignore_patterns=["*_lod00.usd", "*_lod01.usd", "*_lod02.usd", "*_lod03.usd"])
EOF

mkdir -p "$PRISM_DATA/raw/ycb"
python -c "import json; print('\n'.join(json.load(open('configs/splits/object_folds.json'))['folds']['ycb']))" |
while read -r name; do
    curl -fL "http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/data/google/${name}_google_16k.tgz" |
        tar -xz -C "$PRISM_DATA/raw/ycb"
done
```

The download filters select 15.6 GB (XDen-1K), 9.8 GB and 1.7 GB (ALLSIDES)
according to the file listings of the repositories; they were checked
against the listings, the downloads themselves were not repeated. Without
the filters the complete repositories are downloaded, which also works. Use
of the datasets is subject to their licences; cite their authors
([docs/datasets.md](docs/datasets.md)).

## 10. Dataset directory configuration

All scripts find the data in this order: the option `--data-root`, a
`data_root:` entry in the configuration file, the environment variable
`PRISM_DATA`. Nothing else is machine-specific; all other paths in
`configs/` are relative to the repository root.

```
$PRISM_DATA/
  raw/xden1k/metadata.json, raw/xden1k/dataset/<id>/...
  raw/allsides/<object>/simready_usd/...
  raw/allsides_sample/usda/<object>/simready_usd/...
  raw/ycb/<object>/google_16k/...
  processed/<dataset>/<id>/...            written by scripts/prepare_data.py
  processed/appearance_pca128.npz         written by the stage `pca`
```

The sub-directories are set by `raw_dir` (and `lod04_raw_dir` for ALLSIDES)
in `configs/dataset_configs/<dataset>.yaml`. The image encoders are set by
`encoders:` in `configs/final_pipeline.yaml` (a Hugging Face id or a local
directory).

## 11. Dataset preprocessing

```bash
# CPU stages
python scripts/prepare_data.py --dataset xden     --stages convert grid descriptors reference
python scripts/prepare_data.py --dataset allsides --stages convert grid descriptors
python scripts/prepare_data.py --dataset ycb      --stages convert grid descriptors
# rendering (EGL) and image features (GPU advised, needs the encoders of section 12)
python scripts/prepare_data.py --dataset xden     --stages render features pca
python scripts/prepare_data.py --dataset allsides --stages render features
python scripts/prepare_data.py --dataset ycb      --stages render features
```

| Stage | Output per object | Needs |
|---|---|---|
| `convert` | `mesh.glb` (metres, Y up), `source.json`, `labels.json` (weighed datasets) | usd-core for ALLSIDES |
| `grid` | `grid.npz` (64³ solid and surface, origin, pitch, extents) | |
| `descriptors` | `descriptors.npz` (28 values) | |
| `reference` | XDen-1K: `reference.npz` (registered X-ray reconstruction), `labels.json` | |
| `render` | `views/v00.jpg` … `v09.jpg` | pyrender, EGL |
| `features` | `embedding.npz`; XDen-1K also `lift.npz` | torch, transformers, encoders |
| `pca` | XDen-1K: `appearance_pca128.npz`; fits `processed/appearance_pca128.npz` on the development objects first | |

Every stage is resumable and skips finished objects; failures are logged and
the stage continues. By default only the objects of the split file are
processed (`--ids` and `--limit` restrict further). Formats:
[docs/datasets.md](docs/datasets.md).

## 12. Model weights

**Image encoders (external, not redistributed)**

| Model | Hugging Face id | Licence | Access |
|---|---|---|---|
| DINOv3 ViT-L/16 | [`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) | DINOv3 License (custom) | **gated**: request access on the model page (granted by the model owners), then `huggingface-cli login` |
| SigLIP so400m | [`google/siglip-so400m-patch14-384`](https://huggingface.co/google/siglip-so400m-patch14-384) | Apache-2.0 | public, downloaded on first use |

Both are loaded by `transformers` into the local Hugging Face cache when the
stage `features` first runs. To use local copies, set `encoders.siglip` and
`encoders.dinov3` in `configs/final_pipeline.yaml` to their directories. No
credential is stored in the repository.

**PRISM models**

- **Bundled** (`examples/checkpoints/`, about 5 MB): demonstration models
  for the bundled example object — the three seeds of the tree field and of
  the neural field trained on development folds 0 and 2 of XDen-1K, the mass
  model fitted on the same folds of the three datasets, and the PCA of the
  lifted features (fitted on the 499 development objects). They are
  out-of-fold models for objects of fold 1; they are **not** the system
  evaluated on the confirmation objects.
- **Not bundled and not hosted anywhere**: the final models (trained on all
  development objects), the calibration of the conformal sets and the
  pre-computed features. They have to be recomputed from the datasets:

```bash
python scripts/train.py --out runs/development --train-folds 0 1 2    # final models
python scripts/train.py --out runs/fold0 --train-folds 1 2            # out-of-fold models for fold 0
```

`train.py` fits every ensemble member of `configs/final_pipeline.yaml` for
every seed (tree field on CPU, neural field on GPU or CPU) and the pooled
mass model, and writes `config.yaml`, `field/<member>/seed<k>.{joblib,pt}`,
`mass_model.npz` and `train_info.json`. Existing checkpoints are reused.
`calibration.json` is written by `scripts/reproduce_results.py`
([section 17](#17-reproduction-of-the-reported-results)).

A checkpoint directory is loaded with
`prism.pipeline.FieldEnsemble.load(run_dir, config)` and
`prism.models.mass.TwoStageMassModel.load(run_dir / "mass_model.npz")`;
`scripts/predict.py --checkpoints <run_dir>` does both. Tree-field
checkpoints are joblib pickles: load them only with scikit-learn 1.5.2 and
only from a source you trust.

## 13. Inference

```bash
# bundled example: no dataset, no GPU
python scripts/predict.py --checkpoints examples/checkpoints \
    --object-dir examples/xden_object_781 --dataset xden --out outputs/example --device cpu --save-density
# objects of a prepared dataset
python scripts/predict.py --checkpoints runs/development --dataset xden --folds 3 4 --out outputs/confirmation
```

The first command prints
`xden_object_781: mass 0.0963 kg, centre of mass [-0.0003, 0.0227, -0.0001] m`.

For a mesh of your own (metres, Y up), build an object directory first. This
needs rendering, the image encoders and a PCA model (the bundled one, or the
one fitted during dataset preprocessing):

```bash
python scripts/prepare_data.py --mesh my_object.glb --object-dir objects/my_object \
    --pca examples/checkpoints/appearance_pca128.npz          # optional: --photo photo.jpg
python scripts/predict.py --checkpoints runs/development --object-dir objects/my_object --dataset allsides --out outputs/mine
```

Density fields need the lifted appearance features, which the dataset
preprocessing computes for XDen-1K only (ALLSIDES and YCB are prepared for
the mass model); objects without the needed files are skipped with a
warning.

`--dataset` selects the dataset indicator of the mass model (the source
whose objects resemble yours most). `--mass-kg` replaces the mass model by a
known mass; the field, centre of mass and inertia do not depend on the mass
model. `--seeds` restricts the ensemble; `--device cuda` runs the neural
member on GPU.

## 14. Density-field visualization

```bash
python scripts/visualize_density.py --predictions outputs/example \
    --object-dir examples/xden_object_781 --out outputs/example/figures
python scripts/visualize_density.py --predictions outputs/confirmation --dataset xden --ids 781 --out outputs/figures
```

writes one PNG per object (`<id>_<field>.png`): three orthogonal sections
through the centroid of the solid, for the prediction and — when the object
has an X-ray reference — the reference and the difference. The default
quantity is the relative density (1 = homogeneous); `--absolute` shows
g/cm³; `--field tree_field` or `--field neural_field` shows one member.

## 15. Mass, centre of mass and inertia calculation

`scripts/predict.py` computes them for every object and writes them to
`<id>.json`. They follow from the stored field by exact sums over the voxel
grid (`prism/physical_properties/moments.py`; voxels are point masses at
their centres):

```python
import numpy as np
from prism.physical_properties import physical_properties
from prism.preprocessing.voxelize import load_grid

grid = load_grid("examples/xden_object_781/grid.npz")
stored = np.load("outputs/example/xden_object_781.npz")
props = physical_properties(stored["field_combined"], float(stored["mass_kg"]), grid["pitch"], grid["origin"])
print(props["mass_kg"], props["com_m"], props["inertia_kg_m2"], props["principal_moments_kg_m2"])
```

`props["density_kg_m3"]` is the absolute density volume. A dataset-free
example compares these sums with closed-form values for a two-material
object:

```bash
python examples/synthetic_two_material_object.py
```

## 16. Evaluation

```bash
python scripts/evaluate.py --predictions outputs/example --object-dir examples/xden_object_781
python scripts/evaluate.py --predictions outputs/confirmation --dataset xden \
    --out outputs/confirmation_scores.json --per-object-csv outputs/confirmation_scores.csv
```

The first command prints, for the bundled object, a centre-of-mass error of
0.611 % of the diagonal against 3.535 % for the homogeneous solid (an
illustration, not a representative result). The homogeneous solid is always
scored as baseline; `--baseline DIR` adds a paired comparison with other
stored predictions. Measures, statistics and the meaning of every number:
[docs/evaluation.md](docs/evaluation.md).

## 17. Reproduction of the reported results

```bash
python scripts/reproduce_results.py --out runs/reproduction
```

runs the whole protocol from the prepared data: mass cross-fitting,
out-of-fold field models on the development folds, models trained on all
development objects scored on the confirmation objects, conformal
calibration and the result tables. It needs the three prepared datasets, a
GPU for the neural field (a few GPU hours) and about 16 GB of RAM;
checkpoints and predictions that exist are reused, `--steps` selects parts.
GPU training is not bit-reproducible; expected run-to-run variation and the
checks made on this code are in
[docs/reproducibility.md](docs/reproducibility.md).

The figures in `figures/selected_reproducible_results/` are static copies
from the study, one per dataset and property: `mass_xden1k.png`,
`mass_allsides.png`, `mass_ycb.png` (predicted against reference mass, error
distribution, share of objects within a factor), `density_field_xden1k.png`,
`centre_of_mass_xden1k.png`, `inertia_xden1k.png` (336 confirmation objects,
PRISM against the homogeneous solid) and `density_examples_xden1k.png`
(sections of the reference and of the prediction for six objects). This
repository has no script that redraws them; the numbers behind them are in
the `results.json` and CSV files written by `reproduce_results.py`. Density,
centre of mass and inertia are shown for XDen-1K only because YCB and
ALLSIDES have no interior reference.

### Reported results

Density distribution, centre of mass and inertia — 336 confirmation objects of XDen-1K (models trained on the 499 development objects, three seeds averaged). Reference: X-ray *reconstruction*, not a direct measurement.

| System | CoM error (% of diagonal) | Inertia error (mean abs. log-ratio of principal moments of I/m) | L1 distance of the distribution | Local density error (g/cm³) |
|---|---|---|---|---|
| Homogeneous solid | 2.88 | 0.111 | 0.377 | 0.675 |
| Trees, basic features (earlier field) | 2.38 | 0.076 | 0.298 | 0.579 |
| Tree member | 2.29 | 0.074 | 0.296 | 0.576 |
| Neural member | 2.32 | 0.073 | 0.305 | 0.593 |
| **Hybrid (final)** | **2.25** | **0.072** | **0.292** | **0.572** |

Hybrid against the earlier field: CoM −5.4 % (Holm-adjusted p = 0.026), inertia −5.6 % (p = 0.002), paired sign-flip tests.

Mass — five-fold cross-fit over all objects (835 / 181 / 48 unique objects):

| Dataset | MAE (g) | RMSE (g) | MAPE (%) | Median APE (%) | Mean abs. log error |
|---|---|---|---|---|---|
| XDen-1K (reference = integral of the reconstruction) | 76 | 159 | 42 | 29 | 0.38 |
| ALLSIDES (weighed) | 252 | 516 | 59 | 41 | 0.50 |
| YCB (weighed) | 107 | 191 | 61 | 39 | 0.50 |

A ridge regression on the image embedding and the bounding box is statistically indistinguishable from this mass model (mean abs. log error 0.39 / 0.50 / 0.50).

Material study (development objects, not part of the final system; its code is not in this repository): region-level material predicted by a vision-language model changes the CoM error of the tree member by +0.3 % to +1.0 % (not significant); see [experiments/final_results_summary.md](experiments/final_results_summary.md).

## 18. Expected output files

| Command | Files |
|---|---|
| `prepare_data.py` | `$PRISM_DATA/processed/<dataset>/<id>/` with the files of [section 11](#11-dataset-preprocessing); `processed/appearance_pca128.npz` |
| `train.py --out RUN` | `RUN/config.yaml`, `RUN/field/tree_field/seed{0,1,2}.joblib`, `RUN/field/neural_field/seed{0,1,2}.pt`, `RUN/mass_model.npz`, `RUN/train_info.json` |
| `predict.py --out OUT` | `OUT/<id>.json`: `mass_kg`, `com_m` (mesh frame, metres), `inertia_kg_m2` (3×3, about the centre of mass, mesh axes), `principal_moments_kg_m2`, `ensemble_members`, and `conformal` sets when the checkpoint directory has a `calibration.json` |
| | `OUT/<id>.npz`: `field_combined` (64³ unit-mass field, sums to 1), `field_tree_field`, `field_neural_field`, `mass_kg`, and with `--save-density` `density_kg_m3` (= mass × field / voxel volume) |
| `visualize_density.py --out FIG` | `FIG/<id>_<field>.png` |
| `evaluate.py --out FILE --per-object-csv CSV` | `FILE` (JSON: mass statistics, field / centre-of-mass / inertia scores of the prediction and of the homogeneous solid, paired tests), `CSV` (one row per object) |
| `reproduce_results.py --out RUN` | `RUN/fold{0,1,2}/`, `RUN/development/` (checkpoints, `calibration.json`), `RUN/predictions/{development,confirmation}/<id>.{json,npz}`, `RUN/results.json`, `RUN/per_object_{development,confirmation}.csv`, `RUN/mass_predictions.csv` |

`<id>` is the object id of a dataset, or the name of the directory given to
`--object-dir`. The grid geometry is in the object's `grid.npz`: voxel
`(i, j, k)` is centred at `origin + (index + 0.5) · pitch`.

## 19. Known limitations

- **The density reference is a reconstruction.** XDen-1K density volumes are
  reconstructed from two X-ray views with one value per part. They are not
  measured densities, and the XDen-1K "mass" is the integral of that
  reconstruction, not a weighed mass. Centre-of-mass and inertia accuracy is
  therefore accuracy with respect to this reconstruction.
- **Mass is the weakest output.** The mass model is a regularised linear
  model on mesh descriptors and an image embedding. In our evaluation it was
  not better than a regression on an image embedding and the bounding box,
  and its errors regress toward the mean (light objects over-estimated,
  dense objects under-estimated). Absolute inertia in kg·m² inherits the
  mass error.
- **The gain of the learned field is modest** and concentrated on objects
  whose centre of mass is far from that of the homogeneous solid. For nearly
  homogeneous objects the homogeneous solid remains slightly better: the
  model adds a small spurious contrast. The predicted fields are
  under-confident (less contrast than the reference).
- **Density similarity and physical accuracy are different things.** A field
  with a better voxel-wise score does not necessarily give a better centre
  of mass or inertia, and vice versa.
- **In-domain evaluation only, few hundred training objects.** All results
  are for held-out objects of the same datasets. Transfer to other object
  categories, scales or capture conditions was not established.
- **No untouched hold-out.** The confirmation objects were scored once for
  the final decision, but earlier iterations of the project had already been
  evaluated on them. The development results were selected among many
  variants and are optimistic.
- **Registration quality limits the supervision.** For objects whose X-ray
  occupancy overlaps the mesh poorly the learned field gives no gain.
- **Modelling assumptions.** Closed cavities belong to the integration
  domain (the model can assign them a low density, not zero); voxels are
  point masses; a 64³ grid; the renderer has no image-based lighting, so
  mirror-like metals look darker than in reality; a dataset indicator is an
  input of the mass model, so a new source of objects must be mapped to one
  of the three known datasets.
- **The final trained models are not distributed.** Reproducing the reported
  numbers requires the datasets, the gated DINOv3 encoder, rendering and
  training. What was and was not re-run on this code base is listed in
  [REPOSITORY_AUDIT.md](REPOSITORY_AUDIT.md).

## Citation

If you use this code, please cite it (see `CITATION.cff`) and cite the
datasets and models it builds on: XDen-1K, ALLSIDES, the YCB object set,
DINOv3 and SigLIP.

## Licence

Code: MIT (see `LICENSE`). The bundled example object is derived from
XDen-1K (CC-BY-4.0), see `examples/README.md`. Datasets and pretrained
encoders keep their own licences.
