# Datasets

No dataset is included in this repository (except the derived files of one
XDen-1K object in `examples/`). Download commands and the list of required
files are in the README ("Dataset download"); this page describes the raw
and processed layouts.

## Overview

| Dataset | Objects used | Role | Reference quantity | Licence |
|---|---|---|---|---|
| XDen-1K | 835 | density field, centre of mass, inertia, mass | **reconstruction from two-view X-ray scans, one density value per part**; mass = integral of the reconstructed field | CC-BY-4.0 |
| ALLSIDES (two repositories, see below) | 181 | mass | weighed mass | CC-BY-4.0 |
| YCB object set | 48 | mass | weighed mass | CC-BY-4.0 (stated on the data listing) |

"Objects used" are the objects with complete inputs; they are listed in
`configs/splits/object_folds.json`.

Important: XDen-1K does **not** provide measured densities. Its volumes are
reconstructions of the linear attenuation coefficient from two X-ray views,
with one value per part, converted to density with the dataset's constant
mass-attenuation model. Everything PRISM learns and reports about the
interior of objects is relative to this reconstruction.

## XDen-1K

Snapshot of <https://huggingface.co/datasets/zhangjxx/XDen-1K> in
`$PRISM_DATA/raw/xden1k/`:

```
raw/xden1k/metadata.json                    {id: {"category": ..., "size": [x, y, z] (cm)}}
raw/xden1k/dataset/<id>/mesh.glb            textured part mesh (arbitrary unit)
raw/xden1k/dataset/<id>/ori_image.jpg       photograph (input of the mass model)
raw/xden1k/dataset/<id>/optimized_lac.nii.gz   reconstructed attenuation volume
raw/xden1k/dataset/<id>/dense_pc.ply        occupied voxels in the mesh frame
raw/xden1k/dataset/<id>/part_lac_density.json  attenuation and density of each part
```

Scale: the mesh is scaled so that its longest extent equals the longest size
in `metadata.json`; the X-ray voxel size is that size divided by the longest
occupied extent of the volume.

Reference (`reference.npz`, see `prism/preprocessing/registration.py`): the
volume is registered to the mesh grid with the transform — among the
dataset's own point cloud and axis alignments, each with three translation
variants — that maximises IoU + part purity. Voxels whose attenuation matches
a listed part take that part's density, the others attenuation / 0.17 g/cm³.
Mass, centre of mass and inertia are integrated at the full resolution of the
volume. The registration IoU is stored and used as a training weight.

## ALLSIDES

The 181 objects come from two Hugging Face repositories of the same
publisher (both CC-BY-4.0):

| Repository | Objects used | Mesh used | Local directory |
|---|---|---|---|
| <https://huggingface.co/datasets/ALLSIDES/simready-scanned-objects> (150 objects, levels of detail `lod00`, `lod01`) | 81 | `lod01` | `raw/allsides/` |
| <https://huggingface.co/datasets/ALLSIDES/ALLSIDES-Dataset-Sample>, folder `usda/` (100 objects, `lod00` … `lod04`) | 100 | `lod04` | `raw/allsides_sample/usda/` |

```
<object>/simready_usd/<object>.usd                              physics metadata: weighed mass (physics:mass)
<object>/simready_usd/payloads/*_{base,meshes,physics}.usd      layers referenced by the object file
<object>/simready_usd/payloads/*_meshes_body_<NNN>_lod<NN>.usd  scan meshes
<object>/simready_usd/textures/*_lod<NN>_{albedo,roughness,metallic}.png
```

The two groups were processed at different times, which is why they use
different levels of detail; `configs/dataset_configs/allsides.yaml` lists
the `lod04` objects so that the conversion is identical. 69 of the `lod04`
objects also exist in simready-scanned-objects, but without a `lod04` mesh;
the other 31 exist only in ALLSIDES-Dataset-Sample. Conversion needs
`usd-core`; USD prints warnings about payloads that were not downloaded
(other levels of detail), which are harmless.

## YCB

- Archives `data/google/<object>_google_16k.tgz` of
  <http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/>, the data
  listing linked from <https://www.ycbbenchmarks.com/object-models/>; one
  folder per object:

```
raw/ycb/<object>/google_16k/textured.obj      Z up, metres
raw/ycb/<object>/google_16k/textured.mtl
raw/ycb/<object>/google_16k/texture_map.png
raw/ycb/<object>/google_16k/nontextured.ply   used for the 16 mesh descriptors (original frame)
```

- Masses: the dataset has no machine-readable mass file. The weighed masses
  were transcribed from Table 1 of Calli et al., "Yale-CMU-Berkeley dataset
  for robotic manipulation research", IJRR 36(3), 2017, and cross-checked
  with Table II of Calli et al., IEEE Robotics & Automation Magazine 2015;
  they are in `configs/dataset_configs/ycb_masses.json` with a status per
  object. The 48 objects used are those with a 16k mesh and a reliable mass.
  Instrument and uncertainty are not stated in the papers.

## Processed layout

`scripts/prepare_data.py` writes one directory per object:

```
processed/<dataset>/<id>/
  mesh.glb                  metric mesh (metres, Y up)
  source.json               conversion record (XDen-1K: unit_m, voxel_m, category, size)
  views/v00.jpg … v09.jpg   rendered views, 448 px
  grid.npz                  solid, surf (64³ bool), origin (3), pitch, extents (3)
  descriptors.npz           values (28), names
  lift.npz                  idx (n_surface), feat (n_surface × 1024, float16), nvis   [field dataset only]
  appearance_pca128.npz     idx, feat (n_surface × 128, float16), nvis               [field dataset only]
  embedding.npz             render (2176) and, with a photograph, photo (2176)
  reference.npz             XDen-1K: rho (64³, kg/m³), mass_kg, com, inertia, iou, purity, choice, L, t
  labels.json               mass_kg, mass_source ("weighed" or "xray_reconstruction"), category
processed/appearance_pca128.npz   PCA model: mean, components, scale
```

## Split

`configs/splits/object_folds.json` (SHA-256
`7e0a07ab04730e41ad99bb3efc136f0047ffab52ca942f73f538e16a60dc780c`) assigns
each object to one of five folds, with near-duplicate objects in the same
fold.

| | XDen-1K | ALLSIDES | YCB |
|---|---|---|---|
| development (folds 0–2) | 499 | 109 | 30 |
| confirmation (folds 3–4) | 336 | 72 | 18 |

## Attribution

If you publish results obtained with these datasets, cite their authors:
XDen-1K (arXiv:2512.10668), ALLSIDES (dataset cards on Hugging Face) and the
YCB object set (Calli et al., IJRR 2017).
