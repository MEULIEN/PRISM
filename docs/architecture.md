# Architecture

## Data flow

```
                     ┌────────────────────────── pre-processing (scripts/prepare_data.py) ──────────────────────────┐
 mesh (m, Y up) ───► voxelize ─► grid.npz ─► descriptors.npz (28)
        │                           │
        └─► render ─► 10 views ─► encoders ─┬─► embedding.npz  (SigLIP 1152 + DINOv3 1024, mean over views)
 photograph (XDen-1K) ─────────► encoders ──┘        "photo" entry
                                    └─► lifting (z-buffer) ─► lift.npz ─► PCA ─► appearance_pca128.npz
 X-ray volume (XDen-1K) ─► registration ─► reference.npz   (training target and scoring reference only)
                     └───────────────────────────────────────────────────────────────────────────────────────────────┘

 descriptors + embedding ───────────────► mass model ───────────────► m (kg)
 grid + descriptors + appearance ─► voxel features ─► tree field ─┐
                                                   ─► neural field ┴─► hybrid unit-mass field q
 m, q, grid ─► physical properties: ρ = m q / ΔV, centre of mass, inertia tensor ─► conformal sets
```

## Modules

| Module | Role |
|---|---|
| `prism/preprocessing/voxelize.py` | surface sampling into a 64³ grid, flood fill → `solid`, `surf`, `origin`, `pitch`, `extents` |
| `prism/preprocessing/descriptors.py` | 16 mesh descriptors + 12 grid descriptors |
| `prism/preprocessing/views.py` | camera poses of the ten views, projection |
| `prism/preprocessing/render.py` | pyrender off-screen rendering |
| `prism/preprocessing/encoders.py` | frozen SigLIP so400m and DINOv3 ViT-L/16 |
| `prism/preprocessing/lifting.py` | back-projection of DINOv3 patch features to the visible surface voxels |
| `prism/preprocessing/appearance_pca.py` | label-free PCA of the lifted features |
| `prism/preprocessing/registration.py` | XDen-1K X-ray reconstruction → mesh grid |
| `prism/data/store.py` | per-object directories, mass table |
| `prism/data/{xden,allsides,ycb}.py` | raw data → metric GLB (+ weighed mass) |
| `prism/data/splits.py` | object-level folds |
| `prism/density/voxel_features.py` | **registry of per-voxel feature groups** |
| `prism/density/field.py` | unit-mass normalisation, seed average, geometric mean |
| `prism/models/tree_field.py` | gradient-boosted per-voxel regressor |
| `prism/models/neural_field.py` | MLP trained through centre-of-mass and inertia losses |
| `prism/models/mass.py` | pooled two-stage ridge |
| `prism/physical_properties/moments.py` | mass, centre of mass, inertia tensor |
| `prism/calibration/conformal.py` | split-conformal sets |
| `prism/evaluation/{metrics,statistics}.py` | error measures, sign-flip test, bootstrap, Holm |
| `prism/pipeline.py` | builds / trains / loads the ensemble from the configuration, full prediction of one object |
| `prism/experiment.py` | helpers of the scripts (object lists, prediction files, scoring tables) |
| `scripts/visualize_density.py` | cross-sections of stored fields (prediction, reference, difference) |

## The ensemble is defined in the configuration

`configs/final_pipeline.yaml` lists the feature groups and the ensemble
members:

```yaml
field:
  feature_groups: [geometry, appearance, descriptors, context, multiscale]
  members:
    - {name: tree_field,   type: tree,   ...}
    - {name: neural_field, type: neural, ...}
```

`prism.pipeline` reads this list: `train_field` trains every member for
every seed, `FieldEnsemble.predict` averages the seeds of each member,
combines the members with a voxel-wise geometric mean and normalises the
result to unit mass on the filled solid.

### Adding a feature group

1. In `prism/density/voxel_features.py`, write a function
   `fn(ctx, w) -> array (len(w), k)` and decorate it with
   `@register_group("my_group")`. `ctx` is a `VoxelContext` (filled solid,
   depth map, nearest surface voxel, appearance, descriptors, pitch, and a
   `cached()` helper for per-object volumes); `w` holds the flat indices of
   the requested voxels. A group that needs an additional per-object file
   (written by a new pre-processing stage) reads it from
   `ctx.extras["object_dir"]`.
2. Append `my_group` to `field.feature_groups` in the configuration (all
   members), or give one member its own `feature_groups` list.
3. Retrain. The input width of the neural field follows the features.

### Adding an ensemble member

Add an entry to `field.members` with a new `name` and `type: tree` or
`type: neural`; a new model type needs a branch in
`prism.pipeline.build_member` / `checkpoint_path` and a class with
`fit`, `predict_relative`, `save` and `load`.

## Conventions

- Lengths in metres, masses in kilograms, densities in kg/m³ (reports use g/cm³).
- Mesh frame: Y up. Voxel `(i, j, k)` is centred at `origin + (index + 0.5) · pitch`.
- The integration domain is the *filled solid*: the voxelised solid with all
  enclosed holes filled.
- A field is stored as a unit-mass distribution `q` (sums to 1). The absolute
  density needs the mass: `ρ = m · q / pitch³`.
- The inertia tensor is given about the centre of mass, in mesh axes; voxels
  are point masses.
