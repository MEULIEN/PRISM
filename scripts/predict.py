#!/usr/bin/env python
"""Predict mass, density field, centre of mass and inertia tensor.

Inputs are pre-processed object directories (see scripts/prepare_data.py):
either one stand-alone directory (--object-dir) or objects of a dataset below
the data root (--dataset with --ids or --folds).

Per object the output directory receives
  <id>.json   mass (kg), centre of mass (m, mesh frame), inertia tensor about the
              centre of mass (kg m^2, mesh axes), principal moments, conformal sets
  <id>.npz    field_combined (64^3 unit-mass field), one field_<member> per ensemble
              member, mass_kg and, with --save-density, density_kg_m3

Examples:
  python scripts/predict.py --checkpoints examples/checkpoints \
      --object-dir examples/xden_object_781 --dataset xden --out outputs/example
  python scripts/predict.py --checkpoints runs/development --dataset xden --folds 3 4 --out outputs/confirmation
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prism.config import load_config, resolve_data_root  # noqa: E402
from prism.experiment import (load_splits, object_from_dir, open_stores,  # noqa: E402
                              save_prediction)
from prism.models.mass import TwoStageMassModel  # noqa: E402
from prism.pipeline import FieldEnsemble, load_calibration, predict_object, result_to_json  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", required=True, help="run directory written by scripts/train.py")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--object-dir", default=None, help="one pre-processed object directory")
    parser.add_argument("--dataset", default="xden", help="dataset name (selects the dataset indicator of the mass model)")
    parser.add_argument("--ids", nargs="*", default=None, help="object ids below the data root")
    parser.add_argument("--folds", type=int, nargs="*", default=None, help="predict all objects of these folds")
    parser.add_argument("--config", default=None, help="configuration (default: <checkpoints>/config.yaml)")
    parser.add_argument("--data-root", default=None, help="data directory (default: $PRISM_DATA)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="use only these seeds")
    parser.add_argument("--mass-kg", type=float, default=None, help="use this mass instead of the mass model")
    parser.add_argument("--calibration", default=None, help="calibration file (default: <checkpoints>/calibration.json)")
    parser.add_argument("--save-density", action="store_true", help="also store the absolute density volume")
    parser.add_argument("--device", default="cpu", help="torch device of the neural field")
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = Path(args.checkpoints)
    config = load_config(args.config or run_dir / "config.yaml")
    components = int(config["appearance"]["pca_components"])

    if args.object_dir:
        objects = [object_from_dir(args.object_dir, args.dataset, components)]
    else:
        store = open_stores(config, resolve_data_root(args.data_root, config))[args.dataset]
        ids = args.ids or load_splits(config).ids(args.dataset, args.folds)
        needed = ["grid.npz", "descriptors.npz", f"appearance_pca{components}.npz"]
        if args.mass_kg is None:
            needed.append("embedding.npz")
        complete = store.complete_ids(ids, needed)
        if len(complete) < len(ids):
            print(f"warning: {len(ids) - len(complete)} of {len(ids)} objects lack pre-processed files and are skipped")
        if not complete:
            raise SystemExit(f"no pre-processed object with {', '.join(needed)} was found")
        objects = [store.get(i) for i in complete]

    ensemble = FieldEnsemble.load(run_dir, config, seeds=args.seeds, device=args.device)
    mass_model = None
    if args.mass_kg is None:
        mass_model = TwoStageMassModel.load(run_dir / "mass_model.npz")
    calibration_path = Path(args.calibration) if args.calibration else run_dir / "calibration.json"
    calibration = load_calibration(calibration_path) if calibration_path.exists() else None

    for obj in objects:
        result = predict_object(obj, ensemble, mass_model, args.mass_kg, calibration, config["mass"]["embedding"])
        summary = result_to_json(result)
        summary["ensemble_members"] = {name: len(models) for name, models in ensemble.models.items()}
        save_prediction(args.out, result, summary, args.save_density)
        com = ", ".join(f"{x:.4f}" for x in summary["com_m"])
        print(f"{obj.object_id}: mass {summary['mass_kg']:.4f} kg, centre of mass [{com}] m")
        obj.release()
    print(f"wrote {len(objects)} prediction(s) to {args.out}")


if __name__ == "__main__":
    main()
