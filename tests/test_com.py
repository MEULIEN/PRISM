"""Centre of mass against closed forms."""
import numpy as np
import pytest

from helpers import box_mask, fake_grid, sphere_mask
from prism.density import uniform_field, unit_field
from prism.evaluation import build_reference, field_metrics
from prism.physical_properties import moments, physical_properties, voxel_centres

PITCH = 0.002
N = 64


def test_voxel_centres():
    centres = voxel_centres(4, 0.5, origin=[1.0, 2.0, 3.0])
    assert centres.shape == (4, 4, 4, 3)
    assert np.allclose(centres[0, 0, 0], [1.25, 2.25, 3.25])
    assert np.allclose(centres[3, 2, 1], [2.75, 3.25, 3.75])


def test_uniform_box_com_is_the_box_centre():
    solid = box_mask((20, 30, 10))
    _, com, _ = moments(solid.astype(float), PITCH)
    assert np.allclose(com, np.full(3, N * PITCH / 2), atol=1e-12)


def test_uniform_sphere_com_with_origin():
    origin = np.array([0.1, -0.2, 0.3])
    _, com, _ = moments(sphere_mask(20).astype(float), PITCH, origin=origin)
    assert np.allclose(com, origin + N * PITCH / 2, atol=1e-12)


def test_two_density_dumbbell_com():
    """Two equal cubes along x, densities 8000 and 1000 kg/m^3: the CoM is the mass-weighted mean of their centres."""
    rho = np.zeros((N, N, N))
    rho[10:20, 27:37, 27:37] = 8000.0
    rho[40:50, 27:37, 27:37] = 1000.0
    mass, com, _ = moments(rho, PITCH)
    volume = (10 * PITCH) ** 3
    assert mass == pytest.approx(9000.0 * volume)
    expected_x = (8000.0 * 15 + 1000.0 * 45) / 9000.0 * PITCH
    assert com == pytest.approx([expected_x, 32 * PITCH, 32 * PITCH])


def test_com_does_not_depend_on_the_mass_scale():
    solid = sphere_mask(15)
    q = unit_field(np.random.default_rng(0).uniform(0.5, 2.0, solid.shape), solid)
    a = physical_properties(q, 0.3, PITCH)["com_m"]
    b = physical_properties(q, 30.0, PITCH)["com_m"]
    assert np.allclose(a, b)


def test_com_error_metric():
    """Homogeneous prediction scored against the dumbbell: the CoM error is the analytic offset."""
    rho = np.zeros((N, N, N))
    rho[10:20, 27:37, 27:37] = 8000.0
    rho[40:50, 27:37, 27:37] = 1000.0
    solid = rho > 0
    grid = fake_grid(solid, PITCH)
    mass, com, inertia = moments(rho, PITCH)
    reference = build_reference(grid, {"rho": rho, "mass_kg": mass, "com": com, "inertia": inertia, "iou": 1.0})
    scores = field_metrics(uniform_field(solid), reference)
    offset_m = (30.0 - (8000.0 * 15 + 1000.0 * 45) / 9000.0) * PITCH
    assert scores["com_mm"] == pytest.approx(offset_m * 1000.0)
    assert scores["com_pct"] == pytest.approx(offset_m / np.linalg.norm(grid["extents"]) * 100.0)
    assert reference["offset_pct"] == pytest.approx(scores["com_pct"])
    perfect = field_metrics(rho, reference)
    assert perfect["com_pct"] == pytest.approx(0.0, abs=1e-9)


def test_synthetic_example_runs_and_matches_the_closed_form():
    """examples/synthetic_two_material_object.py: field CoM close to the closed form, uniform solid far off."""
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "examples" / "synthetic_two_material_object.py"
    spec = importlib.util.spec_from_file_location("synthetic_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    argv, sys.argv = sys.argv, [str(path)]
    try:
        out = module.main()
    finally:
        sys.argv = argv
    mass_exact, com_exact, inertia_exact = out["exact"]
    assert out["field"]["mass_kg"] == pytest.approx(mass_exact, rel=0.05)
    assert np.linalg.norm(out["field"]["com_m"] - com_exact) / out["diagonal"] < 0.01
    assert np.linalg.norm(out["uniform"]["com_m"] - com_exact) / out["diagonal"] > 0.10
    ratio = out["field"]["principal_moments_kg_m2"] / np.linalg.eigvalsh(inertia_exact)
    assert np.abs(np.log(ratio)).mean() < 0.06
