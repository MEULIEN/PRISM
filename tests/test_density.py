"""Density fields: normalisation, hybrid combination, voxel features, field models, metrics, statistics."""
import numpy as np
import pytest

from helpers import box_mask, fake_grid, sphere_mask
from prism.calibration import ErrorRadius, widen_quantile_interval
from prism.density import (FEATURE_GROUPS, VoxelContext, feature_matrix, geometric_mean,
                           group_features, hybrid_field, mean_field, register_group,
                           relative_density, sample_voxels, uniform_field, unit_field)
from prism.evaluation import (bootstrap_ci, build_reference, field_metrics, holm,
                              paired_comparison, sign_flip_test)
from prism.models.tree_field import TreeField
from prism.physical_properties import moments

PITCH = 0.002


def test_unit_field_normalisation():
    solid = sphere_mask(15)
    values = np.random.default_rng(0).normal(1.0, 1.0, solid.shape)
    q = unit_field(values, solid)
    assert q.sum() == pytest.approx(1.0)
    assert q.min() >= 0.0
    assert not q[~solid].any()


def test_unit_field_rejects_an_empty_field():
    solid = sphere_mask(5)
    with pytest.raises(ValueError):
        unit_field(np.zeros(solid.shape), solid)


def test_uniform_field_and_relative_density():
    solid = box_mask((10, 12, 14))
    q = uniform_field(solid)
    assert np.allclose(q[solid], 1.0 / solid.sum())
    assert np.allclose(relative_density(q, solid)[solid], 1.0)


def test_hybrid_is_the_normalised_geometric_mean():
    solid = sphere_mask(12)
    rng = np.random.default_rng(1)
    a = unit_field(rng.uniform(0.1, 2.0, solid.shape), solid)
    b = unit_field(rng.uniform(0.1, 2.0, solid.shape), solid)
    h = hybrid_field([a, b], solid)
    expected = np.sqrt(a * b) * solid
    assert np.allclose(h, expected / expected.sum())
    assert h.sum() == pytest.approx(1.0)
    assert not h[~solid].any()


def test_hybrid_of_identical_members_is_the_member():
    solid = box_mask((8, 9, 10))
    a = unit_field(np.random.default_rng(2).uniform(0.5, 1.5, solid.shape), solid)
    assert np.allclose(hybrid_field([a, a], solid), a)


def test_hybrid_lies_between_its_members_voxelwise():
    solid = box_mask((6, 6, 6))
    rng = np.random.default_rng(3)
    a, b = rng.uniform(0.1, 2.0, solid.shape), rng.uniform(0.1, 2.0, solid.shape)
    g = geometric_mean([a, b])
    assert (g >= np.minimum(a, b) - 1e-12).all() and (g <= np.maximum(a, b) + 1e-12).all()
    three = geometric_mean([a, b, a])
    assert np.allclose(three, (a * b * a) ** (1.0 / 3.0))


def test_mean_field_averages_seeds():
    a, b = np.full((4, 4, 4), 1.0), np.full((4, 4, 4), 3.0)
    assert np.allclose(mean_field([a, b]), 2.0)


def _context(k=8):
    solid = box_mask((20, 12, 8)) | sphere_mask(7)
    grid = fake_grid(solid, PITCH)
    idx = np.flatnonzero(grid["surf"])
    rng = np.random.default_rng(0)
    appearance = {"idx": idx, "feat": rng.normal(size=(len(idx), k)).astype(np.float16),
                  "nvis": rng.integers(0, 4, len(idx)).astype(np.uint8)}
    return VoxelContext(grid, np.arange(28, dtype=float), appearance), grid


def test_feature_group_shapes():
    ctx, _ = _context(k=8)
    parts = group_features(ctx, ["geometry", "appearance", "descriptors", "context", "multiscale"])
    n = len(ctx.w_all)
    assert {k: v.shape for k, v in parts.items()} == {
        "geometry": (n, 10), "appearance": (n, 16), "descriptors": (n, 28), "context": (n, 10), "multiscale": (n, 12)}
    assert all(np.isfinite(v).all() and v.dtype == np.float32 for v in parts.values())
    assert 10 + 2 * 128 + 28 + 10 + 12 == 316


def test_feature_values_on_a_box():
    solid = box_mask((20, 12, 8))
    ctx = VoxelContext(fake_grid(solid, PITCH), np.zeros(28))
    w = ctx.w_all
    geometry = group_features(ctx, ["geometry"])["geometry"]
    context = group_features(ctx, ["context"])["context"]
    assert geometry[:, 0].min() == pytest.approx(PITCH)
    assert geometry[:, 0].max() == pytest.approx(4 * PITCH)
    assert np.abs(geometry[:, 3:6]).max() < 0.5
    assert np.allclose(geometry[:, 3:6].mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(context[:, 0], 20 * PITCH) and np.allclose(context[:, 1], 12 * PITCH)
    assert np.allclose(context[:, 3], 8 * PITCH)
    assert np.allclose(context[:, 6], 8 / 20)
    multiscale = group_features(ctx, ["multiscale"])["multiscale"]
    assert np.allclose(multiscale[:, 9:12], 1.0)
    assert len(w) == 20 * 12 * 8


def test_features_of_a_voxel_subset_match_the_full_computation():
    ctx, _ = _context()
    groups = ["geometry", "appearance", "descriptors", "context", "multiscale"]
    full = feature_matrix(ctx, groups)
    picked = sample_voxels(ctx, 50, seed=0, object_id="17")
    assert np.array_equal(sample_voxels(ctx, 50, seed=0, object_id="17"), picked)
    assert not np.array_equal(sample_voxels(ctx, 50, seed=1, object_id="17"), picked)
    rows = np.searchsorted(ctx.w_all, picked)
    assert np.array_equal(feature_matrix(ctx, groups, picked), full[rows])


def test_appearance_uses_the_nearest_surface_voxel():
    ctx, grid = _context()
    surface = ctx.surface_idx
    values = group_features(ctx, ["appearance"], surface)["appearance"]
    assert np.allclose(values[:, :8], ctx.appearance)
    assert np.allclose(values[:, 8:], ctx.appearance - ctx.appearance_mean)


def test_register_a_new_feature_group():
    name = "test_only_height"
    if name not in FEATURE_GROUPS:
        @register_group(name)
        def height(ctx, w):
            return ctx.xyz(w)[:, 1:2] * ctx.pitch
    ctx, _ = _context()
    matrix = feature_matrix(ctx, ["geometry", name])
    assert matrix.shape == (len(ctx.w_all), 11)
    with pytest.raises(KeyError):
        group_features(ctx, ["no_such_group"])
    FEATURE_GROUPS.pop(name)


def test_tree_field_learns_a_simple_density_pattern(tmp_path):
    rng = np.random.default_rng(0)
    features = rng.uniform(-1, 1, size=(4000, 5)).astype(np.float32)
    target = np.where(features[:, 0] > 0, 2.0, 0.5)
    model = TreeField(["a"], boosting={"max_iter": 120}, seed=0).fit(features, target, np.ones(len(target)))
    pred = model.predict_relative(features)
    assert np.abs(pred - target).mean() < 0.05
    low = TreeField(["a"], boosting={"max_iter": 20}, floor=0.7).fit(features, target)
    assert low.predict_relative(features).min() >= 0.7
    model.save(tmp_path / "tree.joblib")
    assert np.allclose(TreeField.load(tmp_path / "tree.joblib").predict_relative(features), pred)


def test_neural_field_training_and_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from prism.models.neural_field import NeuralField, field_moments, to_half

    solid = sphere_mask(6, n=16) | box_mask((12, 4, 4), n=16)
    w = np.flatnonzero(solid)
    xyz = (np.array(np.unravel_index(w, solid.shape)).T + 0.5) * PITCH
    rng = np.random.default_rng(0)
    density = np.where(xyz[:, 0] > xyz[:, 0].mean(), 3.0, 1.0)
    volume = np.zeros(solid.size)
    volume[w] = density / density.sum()
    mass, com, inertia = moments(volume.reshape(solid.shape), PITCH)
    c_t, i_t = field_moments(torch.tensor(density / density.sum()), torch.tensor(xyz))
    assert np.allclose(c_t.numpy(), com) and np.allclose(i_t.numpy(), inertia / mass)

    features = np.c_[xyz / xyz.max(), rng.normal(size=(len(w), 2))].astype(np.float32)
    item = {"X": to_half(features), "xyz": xyz.astype(np.float32), "y": (density / density.mean()).astype(np.float32),
            "com": com, "inertia": inertia / mass, "diagonal": 16 * PITCH, "iou": 1.0}
    voxel_only = NeuralField(["a"], hidden=(32, 32), epochs=1500, lambda_com=0.0, lambda_inertia=0.0,
                             seed=0, device="cpu").fit([item], log=None)
    pred = voxel_only.predict_relative(features)
    pred = pred / pred.mean()
    assert pred.min() > 0
    assert np.abs(pred - item["y"]).mean() < 0.15

    model = NeuralField(["a"], hidden=(32, 32), epochs=600, seed=0, device="cpu").fit([item], log=None)
    pred = model.predict_relative(features).astype(np.float64)
    c_pred, _ = field_moments(torch.tensor(pred / pred.sum()), torch.tensor(xyz))
    assert np.linalg.norm(c_pred.numpy() - com) / item["diagonal"] < 0.01
    uniform_com = xyz.mean(axis=0)
    assert np.linalg.norm(uniform_com - com) / item["diagonal"] > 0.03
    model.save(tmp_path / "field.pt")
    restored = NeuralField.load(tmp_path / "field.pt", device="cpu")
    assert np.allclose(restored.predict_relative(features), model.predict_relative(features), atol=1e-6)


def _two_density_reference():
    rho = np.zeros((64, 64, 64))
    rho[12:32, 24:40, 24:40] = 4000.0
    rho[32:52, 24:40, 24:40] = 1000.0
    solid = rho > 0
    mass, com, inertia = moments(rho, PITCH)
    reference = build_reference(fake_grid(solid, PITCH),
                                {"rho": rho, "mass_kg": mass, "com": com, "inertia": inertia, "iou": 0.9})
    return rho, solid, reference


def test_field_metrics_of_a_perfect_prediction_are_zero():
    rho, _, reference = _two_density_reference()
    scores = field_metrics(rho, reference)
    for key in ("l1", "l2", "l1_block", "density_mae", "com_pct", "com_mm", "inertia_log"):
        assert scores[key] == pytest.approx(0.0, abs=1e-6)


def test_field_metrics_of_the_uniform_solid_closed_form():
    """Reference: half the volume at relative density 1.6, half at 0.4 (mean 1). Uniform prediction: 1 everywhere."""
    _, solid, reference = _two_density_reference()
    scores = field_metrics(uniform_field(solid), reference)
    assert scores["l1"] == pytest.approx(0.6, rel=1e-5)
    assert scores["l2"] == pytest.approx(0.6, rel=1e-5)
    assert scores["l1_block"] == pytest.approx(0.6, rel=1e-5)
    assert scores["density_mae"] == pytest.approx(1.5, rel=1e-5)
    assert reference["iou"] == 0.9


def test_sign_flip_test():
    rng = np.random.default_rng(0)
    assert sign_flip_test(rng.normal(0.5, 1.0, 200)) < 0.001
    assert sign_flip_test(rng.normal(0.0, 1.0, 200)) > 0.05
    assert sign_flip_test(np.array([1.0, -1.0, 2.0, -2.0])) == pytest.approx(1.0)


def test_bootstrap_ci_and_paired_comparison():
    rng = np.random.default_rng(0)
    values = rng.normal(3.0, 1.0, 400)
    mean, low, high = bootstrap_ci(values)
    assert low < mean < high and mean == pytest.approx(values.mean())
    assert high - low == pytest.approx(2 * 1.96 / np.sqrt(400), rel=0.15)
    base = rng.uniform(1.0, 2.0, 300)
    result = paired_comparison(0.9 * base, base)
    assert result["rel_pct"] == pytest.approx(-10.0)
    assert result["p"] < 0.001 and result["ci"][1] < 0


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(holm([0.5, 0.9]), [1.0, 1.0])


def test_error_radius_and_quantile_widening():
    rng = np.random.default_rng(0)
    errors = rng.exponential(2.0, 5000)
    radius = ErrorRadius(0.9).fit(errors)
    assert radius.coverage_on(rng.exponential(2.0, 20000)) == pytest.approx(0.9, abs=0.02)
    assert ErrorRadius.from_dict(radius.to_dict()).radius == radius.radius

    target = rng.normal(size=5000)
    lower, upper = np.full(5000, -0.5), np.full(5000, 0.5)
    c = widen_quantile_interval(lower, upper, target, 0.8)
    assert c > 0
    assert ((target >= lower - c) & (target <= upper + c)).mean() == pytest.approx(0.8, abs=0.01)


def test_bundled_example_object_end_to_end():
    """Hybrid field of the bundled XDen-1K object with the demonstration checkpoints (CPU)."""
    pytest.importorskip("torch")
    from pathlib import Path

    from prism.config import load_config
    from prism.experiment import object_from_dir
    from prism.models.mass import TwoStageMassModel
    from prism.pipeline import FieldEnsemble, predict_object

    examples = Path(__file__).resolve().parents[1] / "examples"
    config = load_config(examples / "checkpoints" / "config.yaml")
    obj = object_from_dir(examples / "xden_object_781", "xden")
    ensemble = FieldEnsemble.load(examples / "checkpoints", config, device="cpu")
    assert {name: len(models) for name, models in ensemble.models.items()} == {"tree_field": 3, "neural_field": 3}
    result = predict_object(obj, ensemble, TwoStageMassModel.load(examples / "checkpoints" / "mass_model.npz"))

    solid = obj.reference["solid"]
    combined = result["fields"]["combined"]
    assert combined.sum() == pytest.approx(1.0) and combined.min() >= 0 and not combined[~solid].any()
    expected = np.sqrt(np.maximum(result["fields"]["tree_field"], 1e-12)
                       * np.maximum(result["fields"]["neural_field"], 1e-12)) * solid
    assert np.allclose(combined, expected / expected.sum())
    assert result["density_kg_m3"].sum() * obj.grid["pitch"] ** 3 == pytest.approx(result["mass_kg"])
    scores = field_metrics(combined, obj.reference, result["mass_kg"])
    uniform = field_metrics(uniform_field(solid), obj.reference)
    assert scores["com_pct"] == pytest.approx(0.611, abs=0.01)
    assert uniform["com_pct"] == pytest.approx(3.535, abs=0.01)
    assert scores["l1"] < uniform["l1"]
    assert 0.05 < result["mass_kg"] < 0.2
