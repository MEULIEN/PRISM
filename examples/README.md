# Examples

## 1. Synthetic two-material object (no data, no checkpoint)

```bash
python examples/synthetic_two_material_object.py
```

Builds a mallet with trimesh (light handle, dense head; dimensions and
densities in `example_config.yaml`), voxelises it like a real mesh, assigns a
two-valued density field and integrates mass, centre of mass and inertia
tensor. The output compares the integrals with the closed-form values of the
two primitives and with the homogeneous-solid assumption.

## 2. One XDen-1K object with demonstration checkpoints (no dataset download, CPU)

```bash
python scripts/predict.py --checkpoints examples/checkpoints \
    --object-dir examples/xden_object_781 --dataset xden --out outputs/example --device cpu
python scripts/evaluate.py --predictions outputs/example --object-dir examples/xden_object_781
python scripts/visualize_density.py --predictions outputs/example \
    --object-dir examples/xden_object_781 --out outputs/example/figures
```

### What is bundled

`xden_object_781/` — pre-computed inputs of XDen-1K object 781 (a
screwdriver, fold 1 of the split):

| File | Content | How it was made |
|---|---|---|
| `grid.npz` | 64³ voxel grid of the metric mesh | `prepare_data.py`, stage `grid` |
| `descriptors.npz` | 28 object descriptors | stage `descriptors` |
| `appearance_pca128.npz` | DINOv3 patch features lifted to the 2 136 surface voxels, 128 principal components | stages `render`, `features`, `pca` |
| `embedding.npz` | global image embeddings (`photo`: photograph, `render`: mean of ten renders), 2 176-d | stage `features` |
| `reference.npz` | X-ray reconstruction registered to the grid (density on the grid, mass, centre of mass, inertia, registration IoU) | stage `reference` |
| `labels.json` | mass (integral of the reconstruction, not weighed), category | stage `reference` |

The mesh, the photograph, the rendered views and the raw X-ray volume are
not included.

`checkpoints/` — demonstration models, trained **without** this object
(development folds 0 and 2):

| File | Content |
|---|---|
| `field/tree_field/seed{0,1,2}.joblib` | tree field, three seeds, 332 XDen-1K training objects |
| `field/neural_field/seed{0,1,2}.pt` | neural field, three seeds, same objects |
| `mass_model.npz` | pooled mass model, 425 objects of the three datasets |
| `appearance_pca128.npz` | PCA of the lifted DINOv3 features (mean, 128 components, scale), fitted on the 499 development objects |
| `config.yaml` | the pipeline configuration |

There is no `calibration.json`, so no conformal set is written for this
example; `scripts/reproduce_results.py` produces the calibration.

The prediction for object 781 is therefore a genuine out-of-fold prediction.
This object was chosen because it is small (the files stay below 0.5 MB) and
well registered, and the result is favourable (centre-of-mass error 0.6 % of
the diagonal against 3.5 % for the homogeneous solid). **It is an
illustration, not a representative result**; see the README for results
over all objects.

The checkpoints are *not* the models evaluated on the confirmation objects
(those are trained on all development folds with `scripts/train.py`).
The `.joblib` files are pickles written with scikit-learn 1.5.2.

### Attribution

The files in `xden_object_781/` are derived from **XDen-1K**
(<https://xden-1k.github.io/>, <https://huggingface.co/datasets/zhangjxx/XDen-1K>,
paper <https://arxiv.org/abs/2512.10668>), which its dataset card on Hugging
Face licenses under CC-BY-4.0 (<https://creativecommons.org/licenses/by/4.0/>).
Changes: the object was voxelised, its images were encoded with frozen image
models (SigLIP so400m, DINOv3 ViT-L/16) and reduced by a PCA, and its X-ray
reconstruction was registered to the mesh and resampled. The derived files
are redistributed under the same licence (CC-BY-4.0); they are not covered
by the MIT licence of the code.
