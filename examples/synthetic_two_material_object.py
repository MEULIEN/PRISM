#!/usr/bin/env python
"""Dataset-free example: physical properties of a synthetic two-material object.

A mallet is built with trimesh (a light cylindrical handle and a dense box
head), voxelised exactly like a real mesh, and given a density field with one
value per material (sampled at the voxel centres). Mass, centre of mass and inertia tensor are then
integrated from the field and compared with

  * the closed-form values of the two primitives, and
  * the homogeneous-solid assumption (same mass, uniform density),

which shows why an internal density field is needed: the uniform solid gets
the mass right by construction but misplaces the centre of mass.

Run from the repository root (no dataset, no GPU, no checkpoint needed):

    python examples/synthetic_two_material_object.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import trimesh  # noqa: E402
import yaml  # noqa: E402

from prism.density import uniform_field, unit_field  # noqa: E402
from prism.physical_properties import physical_properties, voxel_centres  # noqa: E402
from prism.preprocessing import filled_solid, voxelize_mesh  # noqa: E402


def build_mallet(cfg: dict):
    """Return the mesh and the analytic description of its two parts."""
    length, radius = cfg["handle"]["length_m"], cfg["handle"]["radius_m"]
    head_size = np.array(cfg["head"]["size_m"], dtype=float)
    handle = trimesh.creation.cylinder(radius=radius, height=length, sections=64)
    handle.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    head_centre = np.array([length / 2 + head_size[0] / 2, 0.0, 0.0])
    head = trimesh.creation.box(extents=head_size)
    head.apply_translation(head_centre)
    parts = {
        "handle": {"mass": cfg["handle"]["density_kg_m3"] * np.pi * radius ** 2 * length, "com": np.zeros(3),
                   "inertia_diag": lambda m: m * np.array([radius ** 2 / 2, (3 * radius ** 2 + length ** 2) / 12,
                                                           (3 * radius ** 2 + length ** 2) / 12])},
        "head": {"mass": cfg["head"]["density_kg_m3"] * float(np.prod(head_size)), "com": head_centre,
                 "inertia_diag": lambda m: m / 12 * np.array([head_size[1] ** 2 + head_size[2] ** 2,
                                                              head_size[0] ** 2 + head_size[2] ** 2,
                                                              head_size[0] ** 2 + head_size[1] ** 2])},
    }
    return trimesh.Scene([handle, head]), parts, head_centre, head_size


def closed_form(parts: dict):
    """Mass, centre of mass and inertia tensor (about the CoM) from the parallel-axis theorem."""
    mass = sum(p["mass"] for p in parts.values())
    com = sum(p["mass"] * p["com"] for p in parts.values()) / mass
    inertia = np.zeros((3, 3))
    for p in parts.values():
        d = p["com"] - com
        inertia += np.diag(p["inertia_diag"](p["mass"])) + p["mass"] * (d @ d * np.eye(3) - np.outer(d, d))
    return mass, com, inertia


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(Path(__file__).with_name("example_config.yaml")))
    args = parser.parse_args()
    with open(args.config) as handle:
        cfg = yaml.safe_load(handle)

    scene, parts, head_centre, head_size = build_mallet(cfg)
    grid_cfg = cfg["grid"]
    grid = voxelize_mesh(scene, n=grid_cfg["resolution"], margin=grid_cfg["margin_voxels"],
                         n_samples=grid_cfg["surface_samples"])
    solid = filled_solid(grid["solid"])
    pitch = grid["pitch"]
    print(f"voxel grid {solid.shape}, pitch {pitch * 1000:.2f} mm, {int(solid.sum())} solid voxels")

    centres = voxel_centres(solid.shape[0], pitch, grid["origin"])
    in_head = (np.abs(centres - head_centre) <= head_size / 2).all(axis=-1)
    length, radius = cfg["handle"]["length_m"], cfg["handle"]["radius_m"]
    in_handle = (np.abs(centres[..., 0]) <= length / 2) & (centres[..., 1] ** 2 + centres[..., 2] ** 2 <= radius ** 2)
    rho = np.select([in_head, in_handle], [cfg["head"]["density_kg_m3"], cfg["handle"]["density_kg_m3"]], 0.0) * solid

    mass_voxels = float(rho.sum() * pitch ** 3)
    q = unit_field(rho, solid)
    voxel_inertia = cfg["physical_properties"]["voxel_inertia"]
    field = physical_properties(q, mass_voxels, pitch, grid["origin"], voxel_inertia)
    uniform = physical_properties(uniform_field(solid), mass_voxels, pitch, grid["origin"], voxel_inertia)
    mass_exact, com_exact, inertia_exact = closed_form(parts)

    diagonal = float(np.linalg.norm(grid["extents"]))
    np.set_printoptions(precision=4, suppress=True)
    print(f"\nmass             closed form {mass_exact:.4f} kg | density field {field['mass_kg']:.4f} kg "
          f"({100 * (field['mass_kg'] / mass_exact - 1):+.1f} %, discretisation)")
    print(f"centre of mass   closed form {com_exact * 1000} mm")
    for name, result in (("density field", field), ("uniform solid", uniform)):
        error = np.linalg.norm(result["com_m"] - com_exact)
        print(f"  {name:14s} {result['com_m'] * 1000} mm   error {error * 1000:.2f} mm = {100 * error / diagonal:.2f} % of the diagonal")
    print(f"principal moments closed form {np.linalg.eigvalsh(inertia_exact) * 1e4} x 1e-4 kg m^2")
    for name, result in (("density field", field), ("uniform solid", uniform)):
        ratio = result["principal_moments_kg_m2"] / np.linalg.eigvalsh(inertia_exact)
        print(f"  {name:14s} {result['principal_moments_kg_m2'] * 1e4} x 1e-4 kg m^2   "
              f"mean |ln ratio| {np.abs(np.log(ratio)).mean():.3f}")
    return {"field": field, "uniform": uniform, "exact": (mass_exact, com_exact, inertia_exact), "diagonal": diagonal}


if __name__ == "__main__":
    main()
