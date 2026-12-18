"""XDen-1K: raw files to a metric mesh and scale information.

The mesh is scaled so that its longest extent equals the longest size given
in ``metadata.json`` (centimetres); the X-ray voxel size follows from the
longest occupied extent of the volume. Raw layout: docs/datasets.md.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import trimesh

from .nifti import load_nifti

REQUIRED_FILES = ("mesh.glb", "optimized_lac.nii.gz", "part_lac_density.json", "ori_image.jpg", "dense_pc.ply")


def load_metadata(raw_root) -> dict:
    return json.loads((Path(raw_root) / "metadata.json").read_text())


def raw_object_dir(raw_root, object_id: str) -> Path:
    return Path(raw_root) / "dataset" / str(object_id)


def has_all_files(raw_root, object_id: str) -> bool:
    directory = raw_object_dir(raw_root, object_id)
    return all((directory / name).exists() for name in REQUIRED_FILES)


def convert_object(raw_root, object_id: str, metadata: dict, out_dir) -> dict:
    """Write the metric ``mesh.glb`` of one object and return its scale record.

    Returns
    -------
    dict with ``category``, ``size_cm``, ``unit_m`` (metres per unit of the
    original mesh) and ``voxel_m`` (edge of an X-ray voxel in metres).
    """
    raw = raw_object_dir(raw_root, object_id)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    size_cm = np.array(metadata[object_id]["size"], dtype=float)
    scene = trimesh.load(str(raw / "mesh.glb"), process=False)
    unit_cm = size_cm.max() / scene.extents.max()
    scene.apply_scale(unit_cm / 100.0)
    target = out_dir / "mesh.glb"
    if not target.exists():
        partial = out_dir / "mesh.glb.part"
        partial.write_bytes(scene.export(file_type="glb"))
        os.replace(partial, target)
    del scene

    lac, _ = load_nifti(raw / "optimized_lac.nii.gz")
    occupied = np.argwhere(lac > 1e-4)
    extent_voxels = occupied.max(axis=0) - occupied.min(axis=0) + 1
    voxel_cm = float(size_cm.max() / extent_voxels.max())
    return {"category": metadata[object_id]["category"], "size_cm": [float(x) for x in size_cm],
            "unit_m": float(unit_cm) / 100.0, "voxel_m": voxel_cm / 100.0}
