#!/usr/bin/env python
"""Pre-process a dataset into per-object directories (see docs/datasets.md).

Stages (run in this order; every stage is resumable and skips finished objects):

  convert      raw files -> processed/<dataset>/<id>/mesh.glb (metres, Y up) and labels
  grid         mesh -> 64^3 voxel grid (grid.npz)
  descriptors  mesh + grid -> 28 object descriptors (descriptors.npz)
  render       mesh -> ten views (views/v00.jpg ... v09.jpg)            [needs pyrender + EGL]
  features     views (+ photograph) -> image embeddings (embedding.npz) and, for the
               dataset with a density reference, lifted DINOv3 features (lift.npz)
                                                                        [needs torch + transformers, GPU advised]
  pca          lifted features -> appearance_pca<K>.npz (fits the PCA on the development objects first)
  reference    XDen-1K only: register the X-ray reconstruction to the grid (reference.npz)

Single-mesh mode (--mesh): pre-process one mesh of your own (metres, Y up) into an object
directory for scripts/predict.py. Stages grid, descriptors, render, features and pca apply; the
pca stage needs the PCA model fitted on the training data (--pca, default: the one in the data root).

Examples:
  python scripts/prepare_data.py --dataset xden --stages convert grid descriptors reference
  python scripts/prepare_data.py --dataset ycb --stages all
  python scripts/prepare_data.py --mesh my_object.glb --object-dir objects/my_object [--photo photo.jpg]
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from prism.config import (load_config, load_dataset_config, resolve_data_root,  # noqa: E402
                          resolve_repo_path)
from prism.data.splits import Splits  # noqa: E402
from prism.data.store import ObjectStore  # noqa: E402

STAGES = ["convert", "grid", "descriptors", "render", "features", "pca", "reference"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=None, choices=["xden", "allsides", "ycb"])
    parser.add_argument("--mesh", default=None, help="single-mesh mode: mesh file in metres, Y up")
    parser.add_argument("--object-dir", default=None, help="single-mesh mode: output object directory")
    parser.add_argument("--photo", default=None, help="single-mesh mode: optional photograph of the object")
    parser.add_argument("--pca", default=None, help="single-mesh mode: appearance PCA model (.npz)")
    parser.add_argument("--stages", nargs="+", default=["all"], choices=STAGES + ["all"])
    parser.add_argument("--config", default=None, help="pipeline configuration (default: configs/final_pipeline.yaml)")
    parser.add_argument("--data-root", default=None, help="data directory (default: $PRISM_DATA)")
    parser.add_argument("--ids", nargs="*", default=None, help="restrict to these object ids")
    parser.add_argument("--limit", type=int, default=None, help="process at most this many objects per stage")
    parser.add_argument("--all-raw-objects", action="store_true",
                        help="process every raw object instead of the objects listed in the split file")
    parser.add_argument("--device", default=None, help="torch device of the image encoders (default: cuda if available)")
    return parser.parse_args()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=1))


def run_stage(name: str, ids: list, done, work, limit=None) -> None:
    """Apply ``work(id)`` to every id for which ``done(id)`` is false; log failures and continue."""
    todo = [i for i in ids if not done(i)][:limit]
    print(f"[{name}] {len(ids) - len([i for i in ids if not done(i)])} done, {len(todo)} to do", flush=True)
    failed = 0
    for k, object_id in enumerate(todo):
        try:
            work(object_id)
        except Exception as error:
            failed += 1
            print(f"[{name}] {object_id} FAILED: {type(error).__name__}: {error}", flush=True)
            traceback.print_exc(limit=2)
        if (k + 1) % 50 == 0:
            print(f"[{name}] {k + 1} / {len(todo)}", flush=True)
    print(f"[{name}] finished, {failed} failed", flush=True)


def prepare_single_mesh(args, config) -> None:
    """Pre-process one mesh into ``--object-dir`` (no label, no reference)."""
    import shutil

    from prism.preprocessing.descriptors import DESCRIPTOR_NAMES, object_descriptors
    from prism.preprocessing.voxelize import load_grid, save_grid, voxelize_mesh

    out = Path(args.object_dir)
    out.mkdir(parents=True, exist_ok=True)
    stages = STAGES if "all" in args.stages else args.stages
    mesh = out / ("mesh" + Path(args.mesh).suffix.lower())
    if not mesh.exists():
        shutil.copyfile(args.mesh, mesh)
    components = int(config["appearance"]["pca_components"])
    if "grid" in stages:
        grid_cfg = config["grid"]
        save_grid(out / "grid.npz", voxelize_mesh(mesh, n=grid_cfg["resolution"], margin=grid_cfg["margin_voxels"],
                                                  n_samples=grid_cfg["surface_samples"]))
    if "descriptors" in stages:
        values = object_descriptors(mesh, load_grid(out / "grid.npz"))
        np.savez(out / "descriptors.npz", values=values, names=np.array(DESCRIPTOR_NAMES))
    if "render" in stages:
        from prism.preprocessing.render import render_object

        render_object(mesh, out / "views", config["views"])
    if "features" in stages:
        from PIL import Image

        from prism.preprocessing.encoders import ImageEncoders, photo_embedding
        from prism.preprocessing.lifting import lift_features

        enc_cfg = config["encoders"]
        encoders = ImageEncoders(enc_cfg["siglip"], enc_cfg["dinov3"], device=args.device,
                                 dino_size=enc_cfg["dino_image_size"])
        images = [Image.open(out / "views" / f"v{k:02d}.jpg").convert("RGB") for k in range(10)]
        embedding = {"render": encoders.global_embedding(images)}
        if args.photo:
            embedding["photo"] = photo_embedding(encoders, Image.open(args.photo))
        np.savez(out / "embedding.npz", **embedding)
        np.savez(out / "lift.npz", **lift_features(load_grid(out / "grid.npz"), images, encoders, config["views"]))
    if "pca" in stages:
        from prism.preprocessing.appearance_pca import AppearancePCA

        model = args.pca or resolve_data_root(args.data_root, config) / "processed" / f"appearance_pca{components}.npz"
        with np.load(out / "lift.npz") as z:
            lifted = {k: z[k] for k in z.files}
        np.savez(out / f"appearance_pca{components}.npz", **AppearancePCA.load(model).transform(lifted))
    print(f"object directory: {out}  (stages: {', '.join(s for s in STAGES if s in stages and s not in ('convert', 'reference'))})")


def main():
    args = parse_args()
    config = load_config(args.config)
    if args.mesh:
        if not args.object_dir:
            raise SystemExit("--mesh needs --object-dir")
        return prepare_single_mesh(args, config)
    if not args.dataset:
        raise SystemExit("give --dataset, or --mesh with --object-dir")
    ds_config = load_dataset_config(args.dataset)
    data_root = resolve_data_root(args.data_root, config)
    raw_root = data_root / ds_config["raw_dir"]
    components = int(config["appearance"]["pca_components"])
    store = ObjectStore(data_root, args.dataset, components)
    splits = Splits(resolve_repo_path(config["split"]["file"]), config["split"]["development_folds"],
                    config["split"]["confirmation_folds"])
    stages = STAGES if "all" in args.stages else [s for s in STAGES if s in args.stages]
    is_field_dataset = args.dataset == config["field_dataset"]

    if args.ids:
        ids = list(args.ids)
    elif args.all_raw_objects:
        ids = raw_ids(args.dataset, raw_root)
        if ds_config.get("lod04_raw_dir"):
            ids = sorted(set(ids) | set(raw_ids(args.dataset, data_root / ds_config["lod04_raw_dir"])))
    else:
        ids = splits.ids(args.dataset)

    def odir(object_id) -> Path:
        return store.object_dir(object_id)

    for stage in stages:
        if stage == "convert":
            run_stage(stage, ids, lambda i: (odir(i) / "mesh.glb").exists() and (odir(i) / "source.json").exists(),
                      make_converter(args.dataset, raw_root, ds_config, store, data_root), args.limit)

        elif stage == "grid":
            from prism.preprocessing.voxelize import save_grid, voxelize_mesh

            grid_cfg = config["grid"]

            def work(i):
                grid = voxelize_mesh(odir(i) / "mesh.glb", n=grid_cfg["resolution"], margin=grid_cfg["margin_voxels"],
                                     n_samples=grid_cfg["surface_samples"])
                save_grid(odir(i) / "grid.npz", grid)

            run_stage(stage, ids, lambda i: (odir(i) / "grid.npz").exists(), work, args.limit)

        elif stage == "descriptors":
            from prism.preprocessing.descriptors import DESCRIPTOR_NAMES, object_descriptors
            from prism.preprocessing.voxelize import load_grid

            def work(i):
                source = ds_config.get("descriptor_mesh")
                mesh = raw_root / i / source if source else odir(i) / "mesh.glb"
                values = object_descriptors(mesh, load_grid(odir(i) / "grid.npz"))
                np.savez(odir(i) / "descriptors.npz", values=values, names=np.array(DESCRIPTOR_NAMES))

            run_stage(stage, ids, lambda i: (odir(i) / "descriptors.npz").exists(), work, args.limit)

        elif stage == "render":
            from prism.preprocessing.render import render_object

            run_stage(stage, ids, lambda i: (odir(i) / "views" / "v09.jpg").exists(),
                      lambda i: render_object(odir(i) / "mesh.glb", odir(i) / "views", config["views"]), args.limit)

        elif stage == "features":
            run_features(args, config, ds_config, ids, odir, raw_root, is_field_dataset)

        elif stage == "pca":
            if not is_field_dataset:
                print("[pca] skipped: only the dataset with a density reference uses lifted features")
                continue
            run_pca(config, store, splits, ids, odir, args.limit)

        elif stage == "reference":
            if not ds_config.get("has_density_reference"):
                print("[reference] skipped: this dataset has no density reference")
                continue
            from prism.preprocessing.registration import register_reference
            from prism.preprocessing.voxelize import load_grid

            def work(i):
                source = json.loads((odir(i) / "source.json").read_text())
                reference = register_reference(raw_root / "dataset" / i, load_grid(odir(i) / "grid.npz"),
                                               source["unit_m"], source["voxel_m"], object_id=i)
                np.savez_compressed(odir(i) / "reference.npz", **reference)
                write_json(odir(i) / "labels.json", {
                    "mass_kg": reference["mass_kg"], "mass_source": ds_config["mass_source"],
                    "category": source.get("category"), "registration_iou": reference["iou"]})

            run_stage(stage, ids, lambda i: (odir(i) / "reference.npz").exists(), work, args.limit)


def raw_ids(dataset: str, raw_root: Path) -> list:
    if dataset == "xden":
        from prism.data.xden import has_all_files, load_metadata

        return [i for i in sorted(load_metadata(raw_root), key=int) if has_all_files(raw_root, i)]
    if not raw_root.is_dir():
        return []
    return sorted(p.name for p in raw_root.iterdir() if p.is_dir() and not p.name.startswith("."))


def make_converter(dataset: str, raw_root: Path, ds_config: dict, store: ObjectStore, data_root: Path):
    """Return ``work(id)`` that writes mesh.glb, source.json and (weighed datasets) labels.json."""
    if dataset == "xden":
        from prism.data import xden

        metadata = xden.load_metadata(raw_root)

        def work(i):
            record = xden.convert_object(raw_root, i, metadata, store.object_dir(i))
            write_json(store.object_dir(i) / "source.json", record)

    elif dataset == "ycb":
        from prism.data import ycb

        masses = ycb.load_masses(resolve_repo_path(ds_config["masses_file"]))

        def work(i):
            ycb.convert_object(raw_root, i, store.object_dir(i))
            write_json(store.object_dir(i) / "source.json", {"mesh": "google_16k/textured.obj"})
            write_json(store.object_dir(i) / "labels.json", {"mass_kg": masses[i], "mass_source": "weighed"})

    else:
        from prism.data import allsides

        lod04 = set(ds_config.get("lod04_objects") or [])
        lod04_root = data_root / ds_config["lod04_raw_dir"] if ds_config.get("lod04_raw_dir") else raw_root

        def work(i):
            lod = "lod04" if i in lod04 else ds_config["default_lod"]
            root = lod04_root if i in lod04 and (lod04_root / i).is_dir() else raw_root
            allsides.convert_object(root, i, store.object_dir(i), lod=lod)
            write_json(store.object_dir(i) / "source.json", {"lod": lod})
            write_json(store.object_dir(i) / "labels.json",
                       {"mass_kg": allsides.read_mass_kg(root, i), "mass_source": "weighed"})

    return work


def run_features(args, config, ds_config, ids, odir, raw_root, lift: bool) -> None:
    """Image embeddings (all datasets) and lifted patch features (field dataset)."""
    def done(i):
        return (odir(i) / "embedding.npz").exists() and (not lift or (odir(i) / "lift.npz").exists())

    if all(done(i) for i in ids):
        print("[features] nothing to do")
        return
    from PIL import Image

    from prism.preprocessing.encoders import ImageEncoders, photo_embedding
    from prism.preprocessing.lifting import lift_features
    from prism.preprocessing.voxelize import load_grid

    enc_cfg = config["encoders"]
    encoders = ImageEncoders(enc_cfg["siglip"], enc_cfg["dinov3"], device=args.device,
                             dino_size=enc_cfg["dino_image_size"])

    def work(i):
        images = [Image.open(odir(i) / "views" / f"v{k:02d}.jpg").convert("RGB") for k in range(10)]
        embedding = {"render": encoders.global_embedding(images)}
        if ds_config.get("has_photograph"):
            embedding["photo"] = photo_embedding(encoders, Image.open(raw_root / "dataset" / i / "ori_image.jpg"))
        if lift:
            lifted = lift_features(load_grid(odir(i) / "grid.npz"), images, encoders, config["views"])
            np.savez(odir(i) / "lift.npz", **lifted)
        np.savez(odir(i) / "embedding.npz", **embedding)

    run_stage("features", ids, done, work, args.limit)


def run_pca(config, store, splits, ids, odir, limit) -> None:
    """Fit the appearance PCA on the development objects (once) and reduce every object."""
    from prism.preprocessing.appearance_pca import AppearancePCA

    cfg = config["appearance"]
    components = int(cfg["pca_components"])
    model_path = store.pca_path(components)

    def load_lift(i):
        with np.load(odir(i) / "lift.npz") as z:
            return {k: z[k] for k in z.files}

    if model_path.exists():
        pca = AppearancePCA.load(model_path)
    else:
        development = splits.development(store.dataset)
        missing = [i for i in development if not (odir(i) / "lift.npz").exists()]
        if missing:
            raise SystemExit(f"[pca] {len(missing)} development objects have no lift.npz; run the 'features' stage first")
        print(f"[pca] fitting {components} components on {len(development)} development objects", flush=True)
        pca = AppearancePCA(components, int(cfg["pca_samples_per_object"]), int(cfg["pca_seed"]))
        pca.fit(load_lift(i) for i in development)
        pca.save(model_path)
    name = f"appearance_pca{components}.npz"
    run_stage("pca", ids, lambda i: (odir(i) / name).exists(),
              lambda i: np.savez(odir(i) / name, **pca.transform(load_lift(i))), limit)


if __name__ == "__main__":
    main()
