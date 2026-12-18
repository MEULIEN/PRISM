"""YCB object set: Google-scanner meshes (Z up, metres) to metric GLB files, weighed masses.

The masses are those of Table 1 of Calli et al., "Yale-CMU-Berkeley dataset
for robotic manipulation research", IJRR 36(3), 2017, listed in
``configs/dataset_configs/ycb_masses.json``. Raw layout: docs/datasets.md.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import trimesh


def load_masses(path) -> dict:
    """``{object name: mass in kilograms}`` for objects with a listed mass."""
    table = json.loads(Path(path).read_text())["objects"]
    return {name: entry["mass_g"] / 1000.0 for name, entry in table.items() if entry.get("mass_g")}


def source_mesh(raw_root, object_id: str) -> Path:
    return Path(raw_root) / object_id / "google_16k" / "textured.obj"


def convert_object(raw_root, object_id: str, out_dir) -> None:
    """Write ``mesh.glb`` (Y up, metres) of one object."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(str(source_mesh(raw_root, object_id)), force="mesh", process=False)
    mesh.vertices = np.asarray(mesh.vertices)[:, [0, 2, 1]] * np.array([1, 1, -1])
    partial = out_dir / "mesh.glb.part"
    partial.write_bytes(trimesh.Scene(mesh).export(file_type="glb"))
    os.replace(partial, out_dir / "mesh.glb")
