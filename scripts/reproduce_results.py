#!/usr/bin/env python
"""Run the complete evaluation protocol from pre-processed data.

Steps
  1. mass          pooled two-stage ridge: out-of-fold on the development folds, hold-out
                   (development -> confirmation) and five-fold cross-fit over all objects
  2. development   density-field members trained out-of-fold on the development folds of
                   XDen-1K (three folds x seeds), fields predicted for the held-out objects
  3. confirmation  members trained on all development objects, fields predicted for the
                   confirmation objects
  4. calibration   conformal sets from the development out-of-fold errors, coverage on the
                   confirmation objects
  5. report        metrics of the uniform solid, every member and the combined field;
                   paired sign-flip tests, bootstrap intervals, Holm correction

Output directory:
  fold<k>/, development/     checkpoints (see scripts/train.py); development/calibration.json
  predictions/{development,confirmation}/<id>.{json,npz}
  results.json, per_object_{development,confirmation}.csv, mass_predictions.csv

Training the neural field for 3 folds + 1 final model x 3 seeds takes a few
GPU hours; the tree field needs about 16 GB of RAM and a few CPU hours.
Checkpoints and predictions that exist are reused.

Example:
  python scripts/reproduce_results.py --out runs/reproduction
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from prism.calibration.conformal import ErrorRadius, MassInterval  # noqa: E402
from prism.config import REPO_ROOT, load_config, resolve_data_root  # noqa: E402
from prism.experiment import (build_mass_table, compare_systems, field_objects,  # noqa: E402
                              load_prediction, load_splits, mass_report, open_stores,
                              save_prediction, score_objects, summary_table, uniform_scores,
                              write_per_object_csv)
from prism.models.mass import TwoStageMassModel, cross_fit, hold_out  # noqa: E402
from prism.pipeline import (FieldEnsemble, predict_object, result_to_json, save_calibration,  # noqa: E402
                            train_field)

STEPS = ["mass", "development", "confirmation", "calibration", "report"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--config", default=None, help="pipeline configuration (default: configs/final_pipeline.yaml)")
    parser.add_argument("--evaluation-config", default=str(REPO_ROOT / "configs/evaluation_configs/protocol.yaml"))
    parser.add_argument("--data-root", default=None, help="data directory (default: $PRISM_DATA)")
    parser.add_argument("--steps", nargs="+", default=STEPS, choices=STEPS)
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="seeds (default: from the configuration)")
    parser.add_argument("--device", default=None, help="torch device of the neural field (default: cuda if available)")
    return parser.parse_args()


def predict_missing(objects, run_dir, config, out_dir, mass_kg: dict, seeds, device) -> None:
    """Predict and store the fields of the objects that have no prediction file yet."""
    todo = [o for o in objects if not (Path(out_dir) / f"{o.object_id}.npz").exists()]
    if not todo:
        return
    ensemble = FieldEnsemble.load(run_dir, config, seeds=seeds, device=device)
    for obj in todo:
        result = predict_object(obj, ensemble, mass_kg=mass_kg[obj.object_id])
        save_prediction(out_dir, result, result_to_json(result))
        obj.release()


def main():
    args = parse_args()
    config = load_config(args.config)
    with open(args.evaluation_config) as handle:
        protocol = yaml.safe_load(handle)
    data_root = resolve_data_root(args.data_root, config)
    splits = load_splits(config)
    stores = open_stores(config, data_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev_folds, conf_folds = list(splits.development_folds), list(splits.confirmation_folds)
    field_ds = config["field_dataset"]
    datasets = config["datasets"]
    seeds = args.seeds or config["seeds"]
    coverage = float(config["calibration"]["coverage"])
    stats_cfg = protocol["statistics"]
    primary = tuple(protocol["primary_metrics"])

    for name in [f"fold{k}" for k in dev_folds] + ["development"]:
        (out / name).mkdir(exist_ok=True)
        shutil.copyfile(config["_path"], out / name / "config.yaml")

    def make_mass_model():
        return TwoStageMassModel(datasets, seed=int(config["mass"]["inner_seed"]))

    table = build_mass_table(config, stores, splits)
    mass_file = out / "mass_predictions.csv"
    if "mass" in args.steps or not mass_file.exists():
        development_oof = cross_fit(table, dev_folds, make_mass_model)
        model, confirmation = hold_out(table, dev_folds, conf_folds, make_mass_model)
        model.save(out / "development" / "mass_model.npz")
        crossfit = cross_fit(table, protocol["mass"]["cross_fit_folds"], make_mass_model)
        with open(mass_file, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["dataset", "id", "fold", "ln_mass_reference", "ln_mass_development_oof",
                             "ln_mass_hold_out", "ln_mass_cross_fit"])
            for n in range(len(table["ids"])):
                writer.writerow([table["dataset"][n], table["ids"][n], table["fold"][n], table["ln_mass"][n],
                                 development_oof[n], confirmation[n], crossfit[n]])
        print("mass: predictions written", flush=True)
    rows = list(csv.DictReader(open(mass_file)))
    column = lambda name: np.array([float(r[name]) if r[name] not in ("", "nan") else np.nan for r in rows])  # noqa: E731
    mass_dev, mass_conf, mass_cross = column("ln_mass_development_oof"), column("ln_mass_hold_out"), column("ln_mass_cross_fit")
    in_field = table["dataset"] == field_ds
    mass_kg = {i: float(np.exp(d if np.isfinite(d) else c))
               for i, d, c in zip(table["ids"][in_field], mass_dev[in_field], mass_conf[in_field])}

    dev_objects = field_objects(config, stores, splits, dev_folds)
    conf_objects = field_objects(config, stores, splits, conf_folds)
    if "development" in args.steps:
        for k in dev_folds:
            train = [o for o in dev_objects if splits.fold(field_ds, o.object_id) != k]
            test = [o for o in dev_objects if splits.fold(field_ds, o.object_id) == k]
            train_field(config, train, out / f"fold{k}", seeds=seeds, init_tag=k, device=args.device)
            predict_missing(test, out / f"fold{k}", config, out / "predictions/development", mass_kg, seeds, args.device)
    if "confirmation" in args.steps:
        train_field(config, dev_objects, out / "development", seeds=seeds, init_tag=9, device=args.device)
        predict_missing(conf_objects, out / "development", config, out / "predictions/confirmation", mass_kg,
                        seeds, args.device)

    if not {"calibration", "report"} & set(args.steps):
        return

    member_names = [m["name"] for m in config["field"]["members"]]

    def all_scores(objects, part):
        systems = {"uniform": uniform_scores(objects)}
        for name in member_names + ["combined"]:
            systems[name] = score_objects(
                objects, lambda o, name=name: load_prediction(out / "predictions" / part, o.object_id, name)[0],
                mass_kg)
        return systems

    dev_scores = all_scores(dev_objects, "development")
    conf_scores = all_scores(conf_objects, "confirmation")

    dev_rows = np.isfinite(mass_dev)
    mass_interval = MassInterval(coverage).fit(mass_dev[dev_rows], table["ln_mass"][dev_rows], table["dataset"][dev_rows])
    com_radius = ErrorRadius(coverage).fit(dev_scores["combined"]["com_pct"])
    inertia_radius = ErrorRadius(coverage).fit(dev_scores["combined"]["inertia_log"])
    save_calibration(out / "development" / "calibration.json", mass_interval, com_radius, inertia_radius)
    conf_rows = np.isfinite(mass_conf)
    calibration = {
        "coverage_target": coverage,
        "mass": {"factor": {k: float(np.exp(v)) for k, v in mass_interval.log_factor.items()},
                 "coverage_confirmation": mass_interval.coverage_on(mass_conf[conf_rows], table["ln_mass"][conf_rows],
                                                                    table["dataset"][conf_rows])},
        "com": {"radius_pct_diagonal": com_radius.radius,
                "coverage_confirmation": com_radius.coverage_on(conf_scores["combined"]["com_pct"])},
        "inertia": {"radius_log_ratio": inertia_radius.radius,
                    "coverage_confirmation": inertia_radius.coverage_on(conf_scores["combined"]["inertia_log"])},
    }

    results = {"n_development": len(dev_objects), "n_confirmation": len(conf_objects), "seeds": list(seeds),
               "calibration": calibration, "development": {}, "confirmation": {}}
    for part, scores in (("development", dev_scores), ("confirmation", conf_scores)):
        for name, values in scores.items():
            results[part][name] = summary_table(values, list(values))
        results[part]["combined_vs_uniform"] = compare_systems(scores["combined"], scores["uniform"],
                                                               primary=primary, statistics=stats_cfg)
        for name in member_names:
            results[part][f"combined_vs_{name}"] = compare_systems(scores["combined"], scores[name],
                                                                   primary=primary, statistics=stats_cfg)
    offsets = np.array([o.reference["offset_pct"] for o in conf_objects])
    bounds = [0.0] + list(protocol["offset_strata_pct"]) + [np.inf]
    results["confirmation"]["by_reference_offset"] = {
        (f"{lo:g}-{hi:g} %" if np.isfinite(hi) else f">= {lo:g} %"): {"n": int(((offsets >= lo) & (offsets < hi)).sum()),
                             **{name: {key: float(values[key][(offsets >= lo) & (offsets < hi)].mean())
                                       for key in primary}
                                for name, values in conf_scores.items()}}
        for lo, hi in zip(bounds[:-1], bounds[1:]) if ((offsets >= lo) & (offsets < hi)).any()}
    results["mass"] = {"hold_out_confirmation": mass_report(mass_conf, table),
                       "cross_fit_all_objects": mass_report(mass_cross, table),
                       "development_out_of_fold": mass_report(mass_dev, table)}
    (out / "results.json").write_text(json.dumps(results, indent=1))
    write_per_object_csv(out / "per_object_development.csv", dev_objects, dev_scores)
    write_per_object_csv(out / "per_object_confirmation.csv", conf_objects, conf_scores,
                         {"reference_offset_pct": offsets})

    print(f"confirmation objects: {len(conf_objects)}")
    for name, values in conf_scores.items():
        print(f"  {name:14s} CoM {values['com_pct'].mean():.3f} %  inertia {values['inertia_log'].mean():.4f}  "
              f"L1 {values['l1'].mean():.4f}  density MAE {values['density_mae'].mean():.4f} g/cm3")
    for dataset, stats in results["mass"]["cross_fit_all_objects"].items():
        print(f"  mass {dataset:9s} MAPE {stats['mape']:.1f} %  median APE {stats['median_ape']:.1f} %  "
              f"mean |ln ratio| {stats['alde']:.3f}  (n = {stats['n']})")
    print(f"results written to {out / 'results.json'}")


if __name__ == "__main__":
    main()
