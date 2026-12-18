#!/usr/bin/env python
"""Cross-sections of predicted density fields written by scripts/predict.py.

For every predicted object one PNG is written: three orthogonal sections
through the centroid of the filled solid (axes in millimetres from the grid
corner), with one row for the prediction
and, when the object has a registered X-ray reference (XDen-1K; a
reconstruction, not a measured density), one row for the reference and one
for the difference.

The default quantity is the relative density (density divided by the mean
density of the object, 1 = homogeneous), which does not depend on the mass
model. --absolute shows g/cm^3 instead (prediction scaled by the predicted
mass, reference by the reference mass).

Examples:
  python scripts/visualize_density.py --predictions outputs/example \
      --object-dir examples/xden_object_781 --out outputs/example/figures
  python scripts/visualize_density.py --predictions outputs/confirmation --dataset xden --ids 781 --out outputs/figures
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from prism.config import load_config, resolve_data_root  # noqa: E402
from prism.density.field import relative_density, unit_field  # noqa: E402
from prism.experiment import load_prediction, object_from_dir, open_stores, predicted_ids  # noqa: E402
from prism.preprocessing.voxelize import filled_solid  # noqa: E402

AXES = ("x", "y", "z")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", required=True, help="directory written by scripts/predict.py")
    parser.add_argument("--out", required=True, help="output directory of the PNG files")
    parser.add_argument("--object-dir", default=None, help="one stand-alone object directory")
    parser.add_argument("--dataset", default="xden", help="dataset of the predicted objects below the data root")
    parser.add_argument("--ids", nargs="*", default=None, help="restrict to these object ids")
    parser.add_argument("--field", default="combined", help="which stored field to show (combined or a member name)")
    parser.add_argument("--absolute", action="store_true", help="show g/cm^3 instead of the relative density")
    parser.add_argument("--config", default=None, help="pipeline configuration (default: configs/final_pipeline.yaml)")
    parser.add_argument("--data-root", default=None, help="data directory (default: $PRISM_DATA)")
    parser.add_argument("--dpi", type=int, default=150)
    return parser.parse_args()


def section_indices(solid: np.ndarray) -> tuple:
    """Index of the section through the centroid of the solid, for each axis."""
    return tuple(int(round(c)) for c in np.argwhere(solid).mean(axis=0))


def sections(volume: np.ndarray, solid: np.ndarray, indices: tuple) -> list:
    """The three orthogonal sections of ``volume``, masked outside the solid."""
    masked = np.ma.masked_where(~solid, volume)
    return [np.take(masked, index, axis=axis).T for axis, index in enumerate(indices)]


def plot_sections(path, prediction: np.ndarray, solid: np.ndarray, pitch: float, reference: np.ndarray | None = None,
                  unit: str = "relative density", title: str = "", dpi: int = 150) -> None:
    """Write one PNG with the sections of ``prediction`` and, if given, ``reference`` and their difference.

    ``prediction`` and ``reference`` are (n, n, n) volumes in the same unit; ``solid`` is the
    integration domain; ``pitch`` the voxel edge in metres.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    indices = section_indices(solid)
    rows = [("prediction", prediction)]
    if reference is not None:
        rows += [("reference", reference), ("prediction − reference", prediction - reference)]
    top = max(float(np.percentile(v[solid], 99.5)) for _, v in rows[:2])
    span = float(np.percentile(np.abs(rows[-1][1][solid]), 99.5)) if reference is not None else 0.0
    extent_mm = solid.shape[0] * pitch * 1000.0
    figure, grid = plt.subplots(len(rows), 3, figsize=(10.5, 3.4 * len(rows)), squeeze=False, constrained_layout=True)
    for r, (label, volume) in enumerate(rows):
        difference = r == 2
        style = ({"cmap": "RdBu_r", "vmin": -max(span, 1e-12), "vmax": max(span, 1e-12)} if difference
                 else {"cmap": "viridis", "vmin": 0.0, "vmax": max(top, 1e-12)})
        for axis, section in enumerate(sections(volume, solid, indices)):
            panel = grid[r, axis]
            image = panel.imshow(section, origin="lower", extent=(0, extent_mm, 0, extent_mm),
                                 interpolation="nearest", **style)
            horizontal, vertical = [a for a in range(3) if a != axis]
            panel.set_xlabel(f"{AXES[horizontal]} (mm)")
            panel.set_ylabel(f"{AXES[vertical]} (mm)")
            panel.set_title(f"{label}, section {AXES[axis]} = {(indices[axis] + 0.5) * pitch * 1000:.1f} mm", fontsize=9)
        figure.colorbar(image, ax=grid[r, :], shrink=0.85, label=f"difference, {unit}" if difference else unit)
    if title:
        figure.suptitle(title, fontsize=11)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi)
    plt.close(figure)


def visualize_object(obj, predictions, out_dir, field: str = "combined", absolute: bool = False, dpi: int = 150) -> Path:
    """Write ``<out_dir>/<id>_<field>.png`` for one predicted object and return its path."""
    q, mass_kg = load_prediction(predictions, obj.object_id, field)
    grid = obj.grid
    pitch = grid["pitch"]
    has_reference = obj.has("reference.npz")
    solid = obj.reference["solid"] if has_reference else filled_solid(grid["solid"])
    q = unit_field(q, solid)
    reference = None
    if absolute:
        unit = "density in g/cm³"
        prediction = q * mass_kg / pitch ** 3 / 1000.0
        if has_reference:
            reference = obj.reference["rho"].astype(np.float64) / 1000.0
    else:
        unit = "relative density, 1 = homogeneous"
        prediction = relative_density(q, solid)
        if has_reference:
            reference = relative_density(obj.reference["unit"].astype(np.float64), solid)
    note = "reference: X-ray reconstruction" if has_reference else "no reference"
    path = Path(out_dir) / f"{obj.object_id}_{field}.png"
    plot_sections(path, prediction, solid, pitch, reference, unit,
                  f"{obj.object_id} — field '{field}', predicted mass {mass_kg:.4f} kg ({note})", dpi)
    obj.release()
    return path


def main():
    args = parse_args()
    config = load_config(args.config)
    ids = predicted_ids(args.predictions)
    if args.object_dir:
        objects = [object_from_dir(args.object_dir, args.dataset, int(config["appearance"]["pca_components"]))]
    else:
        store = open_stores(config, resolve_data_root(args.data_root, config))[args.dataset]
        objects = [store.get(i) for i in ids]
    wanted = set(ids) & set(args.ids) if args.ids else set(ids)
    objects = [o for o in objects if o.object_id in wanted]
    if not objects:
        raise SystemExit("no predicted object found")
    for obj in objects:
        print(visualize_object(obj, args.predictions, args.out, args.field, args.absolute, args.dpi))
    print(f"wrote {len(objects)} figure(s) to {args.out}")


if __name__ == "__main__":
    main()
