"""Helpers shared by the command-line scripts: object lists, mass tables,
prediction files and scoring."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .config import resolve_repo_path
from .data.splits import Splits
from .data.store import ObjectData, ObjectStore, mass_table
from .density.field import uniform_field
from .evaluation.metrics import FIELD_METRICS, field_metrics, mass_statistics, summarise
from .evaluation.statistics import bootstrap_ci, holm, paired_comparison
from .models.mass import concat_tables

FIELD_FILES = ("grid.npz", "descriptors.npz", "reference.npz")
MASS_FILES = ("descriptors.npz", "embedding.npz", "labels.json")


def load_splits(config: dict) -> Splits:
    split = config["split"]
    return Splits(resolve_repo_path(split["file"]), split["development_folds"], split["confirmation_folds"])


def open_stores(config: dict, data_root) -> dict:
    components = int(config["appearance"]["pca_components"])
    return {name: ObjectStore(data_root, name, components) for name in config["datasets"]}


def field_objects(config: dict, stores: dict, splits: Splits, folds, need_reference: bool = True) -> list:
    """Objects of the field dataset in the given folds that have every needed file."""
    dataset = config["field_dataset"]
    store = stores[dataset]
    files = ["grid.npz", "descriptors.npz", f"appearance_pca{store.appearance_components}.npz"]
    if need_reference:
        files.append("reference.npz")
    ids = splits.ids(dataset, folds)
    complete = store.complete_ids(ids, files)
    if len(complete) < len(ids):
        print(f"warning: {len(ids) - len(complete)} of {len(ids)} {dataset} objects lack pre-processed files")
    return [store.get(i) for i in complete]


def build_mass_table(config: dict, stores: dict, splits: Splits, folds=None) -> dict:
    """Pooled mass table: datasets in configuration order, ids in split-file order."""
    tables = []
    for dataset in config["datasets"]:
        store = stores[dataset]
        ids = store.complete_ids(splits.ids(dataset, folds), MASS_FILES)
        if ids:
            tables.append(mass_table([store.get(i) for i in ids], splits.folds, config["mass"]["embedding"]))
    if not tables:
        raise SystemExit("no object with descriptors, embedding and mass label was found")
    return concat_tables(tables)


def save_prediction(out_dir, result: dict, summary: dict, save_density: bool = False) -> None:
    """Write ``<id>.json`` (scalars) and ``<id>.npz`` (unit-mass fields) for one object."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {f"field_{name}": volume.astype(np.float32) for name, volume in result["fields"].items()}
    if save_density:
        arrays["density_kg_m3"] = result["density_kg_m3"].astype(np.float32)
    np.savez_compressed(out_dir / f"{result['object_id']}.npz", mass_kg=result["mass_kg"], **arrays)
    (out_dir / f"{result['object_id']}.json").write_text(json.dumps(summary, indent=1))


def load_prediction(out_dir, object_id: str, field: str = "combined"):
    """Return (unit field, predicted mass in kg) of one stored prediction."""
    with np.load(Path(out_dir) / f"{object_id}.npz") as z:
        return z[f"field_{field}"].astype(np.float64), float(z["mass_kg"])


def predicted_ids(out_dir) -> list:
    return sorted(p.stem for p in Path(out_dir).glob("*.npz"))


def score_objects(objects: list, get_field, mass_pred: dict | None = None) -> dict:
    """Field metrics of several objects: ``{metric: array}`` in the order of ``objects``.

    ``get_field(obj)`` returns the predicted field of an object.
    """
    rows = []
    for obj in objects:
        mass = None if mass_pred is None else mass_pred.get(obj.object_id)
        rows.append(field_metrics(get_field(obj), obj.reference, mass))
        obj.release()
    return {key: np.array([row[key] for row in rows]) for key in rows[0]}


def uniform_scores(objects: list) -> dict:
    """Scores of the homogeneous-solid baseline."""
    return score_objects(objects, lambda obj: uniform_field(obj.reference["solid"]))


def summary_table(scores: dict, metrics=FIELD_METRICS) -> dict:
    """Mean with bootstrap interval, median and upper quantiles of every metric."""
    out = {}
    for key in metrics:
        if key in scores:
            stats = summarise(scores[key])
            stats["ci95"] = list(bootstrap_ci(scores[key])[1:])
            out[key] = stats
    return out


def compare_systems(scores_a: dict, scores_b: dict, metrics=FIELD_METRICS, primary=("com_pct", "inertia_log"),
                    statistics: dict | None = None) -> dict:
    """Paired comparison of system A against B on every metric, Holm over the primary ones.

    ``statistics`` may set ``sign_flip_permutations``, ``bootstrap_resamples`` and ``seed``.
    """
    st = statistics or {}
    args = (st.get("sign_flip_permutations", 20000), st.get("bootstrap_resamples", 10000), st.get("seed", 0))
    out = {key: paired_comparison(scores_a[key], scores_b[key], *args)
           for key in metrics if key in scores_a and key in scores_b}
    adjusted = holm([out[key]["p"] for key in primary])
    for key, value in zip(primary, adjusted):
        out[key]["holm"] = float(value)
    return out


def write_per_object_csv(path, objects: list, systems: dict, extra: dict | None = None) -> None:
    """One row per object with every metric of every system (``system:metric`` columns)."""
    rows = []
    for n, obj in enumerate(objects):
        row = {"id": obj.object_id}
        for name, values in (extra or {}).items():
            row[name] = values[n]
        for system, scores in systems.items():
            for key, values in scores.items():
                row[f"{system}:{key}"] = float(values[n])
        rows.append(row)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mass_report(pred_ln: np.ndarray, table: dict) -> dict:
    """Mass statistics per dataset for the rows with a prediction."""
    out = {}
    valid = np.isfinite(pred_ln)
    for dataset in np.unique(table["dataset"]):
        rows = valid & (table["dataset"] == dataset)
        if rows.any():
            stats = mass_statistics(pred_ln[rows], table["ln_mass"][rows])
            stats["alde_ci95"] = list(bootstrap_ci(np.abs(pred_ln[rows] - table["ln_mass"][rows]))[1:])
            out[str(dataset)] = stats
    return out


def object_from_dir(directory, dataset: str = "", components: int = 128) -> ObjectData:
    """Open a stand-alone object directory (for example the bundled example)."""
    directory = Path(directory)
    return ObjectData(directory, directory.name, dataset, components)
