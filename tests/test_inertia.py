"""Inertia tensor against closed forms."""
import numpy as np
import pytest

from helpers import box_mask, fake_grid, sphere_mask
from prism.density import uniform_field
from prism.evaluation import build_reference, field_metrics
from prism.physical_properties import moments, physical_properties, principal_moments

PITCH = 0.002
N = 64


def test_uniform_box_inertia_exact_with_voxel_term():
    """With the own inertia of the voxels the discrete tensor of a box is exact: m (b^2 + c^2) / 12."""
    shape = (20, 30, 10)
    a, b, c = (s * PITCH for s in shape)
    mass, _, inertia = moments(box_mask(shape) * 1500.0, PITCH, voxel_inertia=True)
    expected = mass / 12.0 * np.array([b * b + c * c, a * a + c * c, a * a + b * b])
    assert np.allclose(np.diag(inertia), expected, rtol=1e-12)
    assert np.allclose(inertia - np.diag(np.diag(inertia)), 0.0, atol=1e-18)


def test_point_mass_convention_bias_is_small_and_known():
    """Point-mass voxels: each side length s (in voxels) enters as (s^2 - 1) instead of s^2."""
    shape = (20, 30, 10)
    mass, _, inertia = moments(box_mask(shape) * 1500.0, PITCH)
    sx, sy, sz = shape
    expected = mass * PITCH ** 2 / 12.0 * np.array([sy ** 2 + sz ** 2 - 2, sx ** 2 + sz ** 2 - 2, sx ** 2 + sy ** 2 - 2])
    assert np.allclose(np.diag(inertia), expected, rtol=1e-12)
    cube_mass, _, cube = moments(box_mask((20, 20, 20)) * 1.0, PITCH)
    exact = cube_mass * (20 * PITCH) ** 2 / 6.0
    assert cube[0, 0] / exact - 1.0 == pytest.approx(-0.0025, abs=1e-6)


def test_uniform_sphere_inertia():
    radius = 25
    mass, _, inertia = moments(sphere_mask(radius) * 1000.0, PITCH, voxel_inertia=True)
    expected = 0.4 * mass * (radius * PITCH) ** 2
    assert np.allclose(np.diag(inertia), expected, rtol=0.01)
    assert np.allclose(inertia, np.diag(np.diag(inertia)), atol=1e-6 * expected)


def test_dumbbell_inertia_parallel_axis():
    """Two cubes of different density: the tensor follows from the parallel-axis theorem."""
    rho = np.zeros((N, N, N))
    rho[10:20, 27:37, 27:37] = 8000.0
    rho[40:50, 27:37, 27:37] = 1000.0
    mass, com, inertia = moments(rho, PITCH, voxel_inertia=True)
    side = 10 * PITCH
    m1, m2 = 8000.0 * side ** 3, 1000.0 * side ** 3
    d1 = 15 * PITCH - com[0]
    d2 = 45 * PITCH - com[0]
    own = (m1 + m2) * side ** 2 / 6.0
    assert inertia[0, 0] == pytest.approx(own)
    assert inertia[1, 1] == pytest.approx(own + m1 * d1 ** 2 + m2 * d2 ** 2)
    assert inertia[2, 2] == pytest.approx(inertia[1, 1])
    values, vectors = principal_moments(inertia)
    assert values[0] == pytest.approx(own) and abs(vectors[0, 0]) == pytest.approx(1.0)


def test_inertia_scales_linearly_with_mass_and_is_symmetric():
    solid = sphere_mask(12) | box_mask((40, 6, 6))
    q = uniform_field(solid)
    one = physical_properties(q, 1.0, PITCH)
    five = physical_properties(q, 5.0, PITCH)
    assert np.allclose(five["inertia_kg_m2"], 5.0 * one["inertia_kg_m2"])
    assert np.allclose(one["inertia_kg_m2"], one["inertia_kg_m2"].T)
    assert (one["principal_moments_kg_m2"] > 0).all()


def test_inertia_is_independent_of_the_origin():
    rho = box_mask((12, 24, 8)) * 1.0
    _, _, a = moments(rho, PITCH)
    _, _, b = moments(rho, PITCH, origin=[5.0, -3.0, 1.0])
    assert np.allclose(a, b)


def test_inertia_metrics():
    rho = np.zeros((N, N, N))
    rho[10:20, 27:37, 27:37] = 8000.0
    rho[40:50, 27:37, 27:37] = 1000.0
    solid = rho > 0
    mass, com, inertia = moments(rho, PITCH)
    reference = build_reference(fake_grid(solid, PITCH),
                                {"rho": rho, "mass_kg": mass, "com": com, "inertia": inertia, "iou": 1.0})
    perfect = field_metrics(rho, reference, mass_pred=mass)
    for key in ("inertia_log", "inertia_frobenius", "inertia_diagonal", "inertia_abs_log"):
        assert perfect[key] == pytest.approx(0.0, abs=1e-9)
    uniform = field_metrics(uniform_field(solid), reference, mass_pred=2.0 * mass)
    assert uniform["inertia_log"] > 0.05
    mass_uniform, _, inertia_uniform = moments(uniform_field(solid), PITCH)
    ratio = np.linalg.eigvalsh(inertia_uniform / mass_uniform) / np.linalg.eigvalsh(inertia / mass)
    assert uniform["inertia_log"] == pytest.approx(np.abs(np.log(ratio)).mean())
    assert uniform["inertia_abs_log"] == pytest.approx(np.abs(np.log(2.0 * ratio)).mean())
