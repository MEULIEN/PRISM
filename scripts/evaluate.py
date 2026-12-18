#!/usr/bin/env python
"""Score stored predictions against the references.

Density field, centre of mass and inertia are scored for objects that have a
registered X-ray reference (XDen-1K; a reconstruction with one value per
part, not a measured density). Mass is scored for objects with a mass label
(weighed for ALLSIDES / YCB, integral of the reconstruction for XDen-1K).

The homogeneous solid is always scored as a baseline; --baseline adds a
paired comparison against another prediction directory.

Examples:
  python scripts/evaluate.py --predictions outputs/example --object-dir examples/xden_object_781
  python scripts/evaluate.py --predictions outputs/confirmation --dataset xden --out outputs/confirmation_scores.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from prism.config import load_config, resolve_data_root  # noqa: E402
from prism.evaluation.metrics import mass_statistics  # noqa: E402
from prism.experiment import (compare_systems, load_prediction, object_from_dir,  # noqa: E402
                              open_stores, predicted_ids, score_objects, summary_table,
                              uniform_scores, write_per_object_csv)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", required=True, help="directory written by scripts/predict.py")
    parser.add_argument("--object-dir", default=None, help="score one stand-alone object directory")
    parser.add_argument("--dataset", default="xden")
    parser.add_argument("--field", default="combined", help="which stored field to score (combined or a member name)")
    parser.add_argument("--baseline", default=None, help="another prediction directory for a paired comparison")
    parser.add_argument("--config", default=None, help="evaluation or pipeline configuration")
    parser.add_argument("--data-root", default=None, help="data directory (default: $PRISM_DATA)")
    parser.add_argument("--out", default=None, help="write the results to this JSON file")
    parser.add_argument("--per-object-csv", default=None, help="write per-object metrics to this CSV file")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    ids = predicted_ids(args.predictions)
    if args.object_dir:
        objects = [object_from_dir(args.object_dir, args.dataset, int(config["appearance"]["pca_components"]))]
    else:
        store = open_stores(config, resolve_data_root(args.data_root, config))[args.dataset]
        objects = [store.get(i) for i in ids]
    objects = [o for o in objects if o.object_id in set(ids)]
    if not objects:
        raise SystemExit("no predicted object found")
    results = {"n_predictions": len(objects), "field": args.field}

    with_mass = [o for o in objects if o.has("labels.json")]
    mass_pred = {o.object_id: load_prediction(args.predictions, o.object_id, args.field)[1] for o in objects}
    if with_mass:
        pred = np.log([mass_pred[o.object_id] for o in with_mass])
        true = np.log([o.labels["mass_kg"] for o in with_mass])
        results["mass"] = mass_statistics(pred, true)
        results["mass"]["label_source"] = with_mass[0].labels.get("mass_source")

    with_reference = [o for o in objects if o.has("reference.npz")]
    if with_reference:
        scores = score_objects(with_reference, lambda o: load_prediction(args.predictions, o.object_id, args.field)[0],
                               mass_pred)
        uniform = uniform_scores(with_reference)
        systems = {"prediction": scores, "uniform": uniform}
        results["n_with_reference"] = len(with_reference)
        results["prediction"] = summary_table(scores, list(scores))
        results["uniform_solid"] = summary_table(uniform)
        if len(with_reference) > 1:
            results["prediction_vs_uniform"] = compare_systems(scores, uniform)
        if args.baseline:
            base = score_objects(with_reference, lambda o: load_prediction(args.baseline, o.object_id, args.field)[0])
            systems["baseline"] = base
            results["baseline"] = summary_table(base)
            if len(with_reference) > 1:
                results["prediction_vs_baseline"] = compare_systems(scores, base)
        if args.per_object_csv:
            write_per_object_csv(args.per_object_csv, with_reference, systems)
        for name in ("prediction", "uniform"):
            s = systems[name]
            print(f"{name:11s} CoM {s['com_pct'].mean():.3f} % of diagonal | inertia {s['inertia_log'].mean():.4f} | "
                  f"L1 {s['l1'].mean():.4f} | density MAE {s['density_mae'].mean():.4f} g/cm3  (n = {len(with_reference)})")
    if "mass" in results:
        m = results["mass"]
        print(f"mass        MAPE {m['mape']:.1f} % | median APE {m['median_ape']:.1f} % | "
              f"mean |ln ratio| {m['alde']:.3f}  (n = {m['n']}, label: {m['label_source']})")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
