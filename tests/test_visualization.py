"""Density-field cross-sections (scripts/visualize_density.py)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from helpers import box_mask, fake_grid
from prism.density.field import uniform_field
from prism.experiment import object_from_dir
from prism.physical_properties.moments import moments

pytest.importorskip("matplotlib")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "visualize_density.py"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def visualize():
    spec = importlib.util.spec_from_file_location("visualize_density", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def image_size(path):
    data = Path(path).read_bytes()
    assert data[:8] == PNG_SIGNATURE
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


def test_sections_pass_through_the_centroid_and_mask_the_outside(visualize):
    solid = box_mask((20, 10, 6))
    assert visualize.section_indices(solid) == (32, 32, 32)
    volume = np.where(solid, 2.0, 5.0)
    cuts = visualize.sections(volume, solid, (32, 32, 32))
    assert [c.shape for c in cuts] == [(64, 64)] * 3
    assert [int((~np.ma.getmaskarray(c)).sum()) for c in cuts] == [10 * 6, 20 * 6, 20 * 10]
    assert all(float(c.max()) == 2.0 for c in cuts)


def test_plot_sections_writes_one_row_without_reference_and_three_with(visualize, tmp_path):
    solid = box_mask((20, 10, 6))
    prediction = np.where(solid, 1.0, 0.0)
    reference = prediction * np.where(np.arange(64)[:, None, None] < 32, 1.5, 0.5)
    visualize.plot_sections(tmp_path / "one.png", prediction, solid, 0.002, dpi=50)
    visualize.plot_sections(tmp_path / "three.png", prediction, solid, 0.002, reference, dpi=50)
    one, three = image_size(tmp_path / "one.png"), image_size(tmp_path / "three.png")
    assert one[0] == three[0] and 2.9 * one[1] < three[1] < 3.1 * one[1]


def test_visualize_object_reads_a_stored_prediction(visualize, tmp_path):
    solid = box_mask((20, 10, 6))
    grid = fake_grid(solid)
    rho = np.where(solid, 1000.0, 0.0) * np.where(np.arange(64)[:, None, None] < 32, 3.0, 1.0)
    mass, com, inertia = moments(rho, grid["pitch"])
    directory = tmp_path / "object_a"
    directory.mkdir()
    np.savez(directory / "grid.npz", **grid)
    np.savez(directory / "reference.npz", rho=rho.astype(np.float32), mass_kg=mass, com=com, inertia=inertia, iou=1.0)
    (directory / "labels.json").write_text(json.dumps({"mass_kg": mass}))
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    np.savez(predictions / "object_a.npz", field_combined=uniform_field(solid).astype(np.float32), mass_kg=mass)

    for absolute in (False, True):
        path = visualize.visualize_object(object_from_dir(directory), predictions, tmp_path / "figures",
                                          absolute=absolute, dpi=50)
        assert path.name == "object_a_combined.png"
        width, height = image_size(path)
        assert width > 400 and height > 400
