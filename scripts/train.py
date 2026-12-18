#!/usr/bin/env python
"""Train the PRISM models on the objects of some folds.

Trains, for every seed, each member of the density-field ensemble (tree
field on CPU, neural field on GPU or CPU) on the field dataset (XDen-1K), and
the pooled mass model on all datasets. Existing checkpoints are kept, so an
interrupted run can be restarted.

Output directory:
  config.yaml                      copy of the configuration
  field/<member>/seed<k>.joblib    tree field (joblib pickle)
  field/<member>/seed<k>.pt        neural field (weights + input normalisation)
  mass_model.npz                   coefficients of the two-stage ridge
  train_info.json                  folds and object counts

Examples:
  # models used for the confirmation objects: trained on the development folds
  python scripts/train.py --out runs/development --train-folds 0 1 2
  # out-of-fold models for development fold 0
  python scripts/train.py --out runs/fold0 --train-folds 1 2
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prism.config import load_config, resolve_data_root  # noqa: E402
from prism.experiment import build_mass_table, field_objects, load_splits, open_stores  # noqa: E402
from prism.pipeline import train_field, train_mass  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="run directory for the checkpoints")
    parser.add_argument("--train-folds", type=int, nargs="+", default=None,
                        help="folds used for training (default: the development folds)")
    parser.add_argument("--config", default=None, help="pipeline configuration (default: configs/final_pipeline.yaml)")
    parser.add_argument("--data-root", default=None, help="data directory (default: $PRISM_DATA)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="seeds (default: from the configuration)")
    parser.add_argument("--members", nargs="+", default=None, help="train only these ensemble members")
    parser.add_argument("--skip-field", action="store_true", help="do not train the density-field members")
    parser.add_argument("--skip-mass", action="store_true", help="do not fit the mass model")
    parser.add_argument("--device", default=None, help="torch device of the neural field (default: cuda if available)")
    return parser.parse_args()


def init_tag(train_folds, development_folds) -> int:
    """Tag of the neural-field initialisation: the single held-out development fold, else 9."""
    held_out = sorted(set(development_folds) - set(train_folds))
    return held_out[0] if len(held_out) == 1 else 9


def main():
    args = parse_args()
    config = load_config(args.config)
    data_root = resolve_data_root(args.data_root, config)
    splits = load_splits(config)
    stores = open_stores(config, data_root)
    folds = args.train_folds or list(splits.development_folds)
    run_dir = Path(args.out)
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config["_path"], run_dir / "config.yaml")
    info = {"train_folds": folds}

    if not args.skip_field:
        members = config["field"]["members"]
        if args.members:
            members = [m for m in members if m["name"] in args.members]
        objects = field_objects(config, stores, splits, folds)
        info["n_field_objects"] = len(objects)
        train_field(config, objects, run_dir, seeds=args.seeds, members=members,
                    init_tag=init_tag(folds, splits.development_folds), device=args.device)

    if not args.skip_mass:
        table = build_mass_table(config, stores, splits, folds)
        train_mass(table, run_dir, config["datasets"])
        info["n_mass_objects"] = int(len(table["ln_mass"]))
        print(f"mass model fitted on {len(table['ln_mass'])} objects")

    (run_dir / "train_info.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
