"""Mass: integration of the density field, the ridge mass model, mass statistics, conformal intervals."""
import numpy as np
import pytest

from helpers import box_mask, sphere_mask
from prism.calibration import MassInterval, conformal_quantile
from prism.density import unit_field
from prism.evaluation import mass_statistics
from prism.models.mass import TwoStageMassModel, cross_fit, hold_out, inner_out_of_fold
from prism.physical_properties import density_from_unit_field, moments, physical_properties

PITCH = 0.002


def test_uniform_box_mass():
    solid = box_mask((20, 30, 10))
    mass, _, _ = moments(solid * 2700.0, PITCH)
    assert mass == pytest.approx(2700.0 * 0.040 * 0.060 * 0.020, rel=1e-12)


def test_uniform_sphere_mass():
    radius = 25
    mass, _, _ = moments(sphere_mask(radius) * 1000.0, PITCH)
    exact = 1000.0 * 4.0 / 3.0 * np.pi * (radius * PITCH) ** 3
    assert mass == pytest.approx(exact, rel=0.01)


def test_density_from_unit_field_integrates_to_the_given_mass():
    solid = sphere_mask(18)
    rng = np.random.default_rng(0)
    q = unit_field(rng.uniform(0.2, 3.0, solid.shape), solid)
    rho = density_from_unit_field(q, 0.75, PITCH)
    assert rho.min() >= 0 and not rho[~solid].any()
    assert moments(rho, PITCH)[0] == pytest.approx(0.75, rel=1e-12)
    assert physical_properties(q, 0.75, PITCH)["mass_kg"] == pytest.approx(0.75, rel=1e-12)


def _synthetic_table(n=400, seed=0):
    """ln density is linear in two descriptors and one embedding direction, plus a dataset offset."""
    rng = np.random.default_rng(seed)
    descriptors = rng.normal(size=(n, 28))
    embedding = rng.normal(size=(n, 64))
    dataset = np.array(["xden", "allsides", "ycb"])[rng.integers(0, 3, n)]
    offset = np.select([dataset == "xden", dataset == "allsides"], [0.3, -0.2], 0.0)
    ln_volume = rng.normal(-7.0, 1.0, n)
    ln_density = 6.5 + 0.4 * descriptors[:, 0] - 0.3 * descriptors[:, 5] + 0.5 * embedding[:, 3] + offset
    return {"descriptors": descriptors, "embedding": embedding, "dataset": dataset, "ln_volume": ln_volume,
            "ln_mass": ln_volume + ln_density + rng.normal(0, 0.05, n), "fold": rng.integers(0, 5, n)}


def test_two_stage_ridge_recovers_a_linear_model():
    table = _synthetic_table()
    train = {k: v[:300] for k, v in table.items()}
    test = {k: v[300:] for k, v in table.items()}
    model = TwoStageMassModel().fit(train)
    error = np.abs(model.predict(test) - test["ln_mass"])
    assert error.mean() < 0.2
    geometry_only = TwoStageMassModel(use_embedding=False).fit(train)
    assert error.mean() < np.abs(geometry_only.predict(test) - test["ln_mass"]).mean()


def test_volume_term_is_exact():
    """Doubling the volume of an object doubles the predicted mass."""
    table = _synthetic_table()
    model = TwoStageMassModel().fit(table)
    bigger = dict(table, ln_volume=table["ln_volume"] + np.log(2.0))
    assert np.allclose(model.predict(bigger) - model.predict(table), np.log(2.0))


def test_mass_model_save_and_load(tmp_path):
    table = _synthetic_table()
    model = TwoStageMassModel().fit(table)
    model.save(tmp_path / "mass_model.npz")
    restored = TwoStageMassModel.load(tmp_path / "mass_model.npz")
    assert np.allclose(restored.predict(table), model.predict(table), atol=1e-9)


def test_cross_fit_and_hold_out_respect_the_folds():
    table = _synthetic_table()
    pred = cross_fit(table, folds=(0, 1, 2))
    assert np.isfinite(pred[np.isin(table["fold"], (0, 1, 2))]).all()
    assert np.isnan(pred[np.isin(table["fold"], (3, 4))]).all()
    _, held = hold_out(table, (0, 1, 2), (3, 4))
    assert np.isfinite(held[np.isin(table["fold"], (3, 4))]).all()
    assert np.isnan(held[np.isin(table["fold"], (0, 1, 2))]).all()


def test_inner_out_of_fold_is_not_the_in_sample_fit():
    rng = np.random.default_rng(1)
    features = rng.normal(size=(60, 40))
    target = rng.normal(size=60)
    oof = inner_out_of_fold(features, target)
    assert np.corrcoef(oof, target)[0, 1] < 0.5


def test_mass_statistics_known_values():
    true = np.log([1.0, 2.0, 0.5, 4.0])
    pred = np.log([1.0, 4.0, 0.25, 4.4])
    stats = mass_statistics(pred, true)
    assert stats["n"] == 4
    assert stats["mape"] == pytest.approx((0 + 100 + 50 + 10) / 4)
    assert stats["alde"] == pytest.approx((0 + np.log(2) + np.log(2) + np.log(1.1)) / 4)
    assert stats["mae_g"] == pytest.approx((0 + 2000 + 250 + 400) / 4)
    assert stats["within_1.5"] == pytest.approx(50.0)
    assert stats["within_2"] == pytest.approx(100.0)


def test_conformal_mass_interval_coverage():
    rng = np.random.default_rng(0)
    calibration = np.abs(rng.normal(0, 0.4, 2000))
    quantile = conformal_quantile(calibration, 0.9)
    fresh = np.abs(rng.normal(0, 0.4, 20000))
    assert (fresh <= quantile).mean() == pytest.approx(0.9, abs=0.02)

    datasets = np.array(["a"] * 1000 + ["b"] * 1000)
    true = rng.normal(size=2000)
    pred = true + np.where(datasets == "a", 0.1, 0.5) * rng.normal(size=2000)
    interval = MassInterval(0.9).fit(pred, true, datasets)
    assert interval.log_factor["b"] > interval.log_factor["a"]
    low, high = interval.interval(0.0, "a")
    assert low < 1.0 < high and low * high == pytest.approx(1.0)
    restored = MassInterval.from_dict(interval.to_dict())
    assert restored.log_factor == interval.log_factor
