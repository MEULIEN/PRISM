"""Pre-processing: voxelisation, descriptors, camera geometry, visibility, PCA, NIfTI reader, splits."""
import gzip
import struct

import numpy as np
import pytest
import trimesh

from prism.config import load_config, load_dataset_config, resolve_repo_path
from prism.data.nifti import load_nifti
from prism.data.splits import Splits
from prism.preprocessing import filled_solid, grid_descriptors, load_grid, save_grid, voxelize_mesh
from prism.preprocessing.appearance_pca import AppearancePCA
from prism.preprocessing.descriptors import (DESCRIPTOR_NAMES, GRID_NAMES, LN_FILLED_VOLUME, MESH_NAMES,
                                             describe_mesh, mesh_descriptors, object_descriptors)
from prism.preprocessing.lifting import grid_bounds, surface_points, visible
from prism.preprocessing.views import DEFAULT_VIEWS, camera_poses, look_at, project, view_parameters

EXTENTS = np.array([0.12, 0.06, 0.03])


@pytest.fixture(scope="module")
def box_grid():
    return voxelize_mesh(trimesh.creation.box(extents=EXTENTS))


def test_voxelised_box_geometry(box_grid):
    g = box_grid
    assert g["solid"].shape == (64, 64, 64) and g["solid"].dtype == bool
    assert g["pitch"] == pytest.approx(0.12 / 60)
    assert np.allclose(g["extents"], EXTENTS)
    assert np.allclose(g["origin"], -g["pitch"] * 32)
    assert (g["surf"] <= g["solid"]).all()
    volume = g["solid"].sum() * g["pitch"] ** 3
    assert np.prod(EXTENTS) - 1e-12 <= volume <= np.prod(EXTENTS + g["pitch"]) + 1e-12
    occupied = np.argwhere(g["solid"])
    size = (occupied.max(axis=0) - occupied.min(axis=0) + 1) * g["pitch"]
    assert np.all(np.abs(size - EXTENTS) <= 2 * g["pitch"] + 1e-9)
    assert not g["solid"][0].any() and not g["solid"][-1].any()


def test_voxelisation_is_deterministic_and_fills_the_interior(box_grid):
    again = voxelize_mesh(trimesh.creation.box(extents=EXTENTS))
    assert np.array_equal(again["solid"], box_grid["solid"])
    interior = box_grid["solid"] & ~box_grid["surf"]
    assert interior.sum() > 0.5 * box_grid["solid"].sum()


def test_voxelised_sphere_volume_and_scene_input():
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.05)
    grid = voxelize_mesh(trimesh.Scene([sphere]))
    volume = filled_solid(grid["solid"]).sum() * grid["pitch"] ** 3
    assert volume == pytest.approx(4 / 3 * np.pi * 0.05 ** 3, rel=0.12)


def test_filled_solid_closes_internal_cavities():
    solid = np.zeros((16, 16, 16), dtype=bool)
    solid[4:12, 4:12, 4:12] = True
    solid[7:9, 7:9, 7:9] = False
    assert filled_solid(solid).sum() == 8 ** 3


def test_grid_file_round_trip(box_grid, tmp_path):
    save_grid(tmp_path / "grid.npz", box_grid)
    loaded = load_grid(tmp_path / "grid.npz")
    assert np.array_equal(loaded["solid"], box_grid["solid"]) and loaded["pitch"] == box_grid["pitch"]


def test_descriptors_of_a_box(box_grid, tmp_path):
    path = tmp_path / "box.glb"
    trimesh.Scene([trimesh.creation.box(extents=EXTENTS)]).export(str(path))
    raw = describe_mesh(path)
    assert raw["extents"] == pytest.approx(sorted(EXTENTS, reverse=True))
    assert raw["bbox"] == pytest.approx(np.prod(EXTENTS))
    assert raw["hull_vol"] == pytest.approx(np.prod(EXTENTS))
    assert abs(raw["signed_vol"]) == pytest.approx(np.prod(EXTENTS))
    assert raw["area"] == pytest.approx(2 * (0.12 * 0.06 + 0.12 * 0.03 + 0.06 * 0.03))
    assert raw["voxfill_vol"] == pytest.approx(np.prod(EXTENTS), rel=0.25)
    mesh = mesh_descriptors(raw)
    assert len(mesh) == len(MESH_NAMES) == 16
    assert mesh[:3] == pytest.approx(np.log(sorted(EXTENTS, reverse=True)))
    assert mesh[MESH_NAMES.index("hull/bbox")] == pytest.approx(0.0, abs=1e-9)
    grid = grid_descriptors(box_grid)
    assert len(grid) == len(GRID_NAMES) == 12
    filled = filled_solid(box_grid["solid"]).sum() * box_grid["pitch"] ** 3
    assert grid[GRID_NAMES.index("ln_V_filled")] == pytest.approx(np.log(filled))
    assert grid[GRID_NAMES.index("ln_pitch")] == pytest.approx(np.log(box_grid["pitch"]))
    both = object_descriptors(path, box_grid)
    assert len(both) == len(DESCRIPTOR_NAMES) == 28
    assert both[LN_FILLED_VOLUME] == pytest.approx(np.log(filled))


def test_camera_poses():
    bounds = np.array([[-0.06, -0.03, -0.015], [0.06, 0.03, 0.015]])
    poses = camera_poses(bounds)
    assert len(poses) == 10
    radius = np.linalg.norm(bounds[1] - bounds[0]) / 2
    distance = radius / np.sin(np.radians(15)) * 1.05
    for k, (pose, (_, _, d)) in enumerate(zip(poses, view_parameters(bounds))):
        assert np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-12)
        assert np.linalg.norm(pose[:3, 3]) == pytest.approx(d)
        assert d == pytest.approx(distance if k < 8 else 0.55 * distance)
        u, v, z, _ = project(np.zeros((1, 3)), pose, 448, 30)
        assert u[0] == pytest.approx(224) and v[0] == pytest.approx(224) and z[0] == pytest.approx(d)
    pose = look_at(np.array([0.0, 0.0, 2.0]), np.zeros(3))
    u, v, _, _ = project(np.array([[0.1, 0.0, 0.0], [0.0, 0.1, 0.0]]), pose, 448, 30)
    assert u[0] > 224 and v[0] == pytest.approx(224)
    assert v[1] < 224 and u[1] == pytest.approx(224)


def test_visibility_front_faces_only(box_grid):
    """Seen from +z, the surface voxels of the front face are visible and those of the back face are hidden."""
    idx, points = surface_points(box_grid)
    assert len(idx) == box_grid["surf"].sum()
    assert np.allclose(grid_bounds(box_grid), [-EXTENTS / 2, EXTENTS / 2])
    pose = look_at(np.array([0.0, 0.0, 0.6]), np.zeros(3))
    u, v, z, focal = project(points, pose, 448, 30)
    seen = visible(u, v, z, box_grid["pitch"], focal, 448)
    front = points[:, 2] > EXTENTS[2] / 2 - 1.5 * box_grid["pitch"]
    back = points[:, 2] < -EXTENTS[2] / 2 + 1.5 * box_grid["pitch"]
    side = ~front & ~back
    inner_back = back & (np.abs(points[:, 0]) < 0.04) & (np.abs(points[:, 1]) < 0.015)
    assert seen[front].mean() > 0.99
    assert seen[inner_back].mean() < 0.01
    assert front.sum() > 100 and inner_back.sum() > 100 and side.sum() > 0


def test_appearance_pca(tmp_path):
    rng = np.random.default_rng(0)
    basis = rng.normal(size=(4, 32))

    def lifted(n):
        feat = (rng.normal(size=(n, 4)) * [5, 3, 2, 1]) @ basis + 0.01 * rng.normal(size=(n, 32))
        nvis = np.ones(n, dtype=np.uint8)
        nvis[:5] = 0
        return {"idx": np.arange(n, dtype=np.int32), "feat": feat.astype(np.float16), "nvis": nvis}

    objects = [lifted(400) for _ in range(6)]
    pca = AppearancePCA(4, samples_per_object=200).fit(objects)
    reduced = pca.transform(objects[0])
    assert reduced["feat"].shape == (400, 4) and reduced["feat"].dtype == np.float16
    assert not reduced["feat"][:5].any()
    seen = reduced["feat"][5:].astype(np.float32)
    assert seen[:, 0].std() == pytest.approx(1.0, rel=0.15)
    assert seen[:, 0].std() > seen[:, 1].std() > seen[:, 3].std()
    pca.save(tmp_path / "pca.npz")
    again = AppearancePCA.load(tmp_path / "pca.npz").transform(objects[0])
    assert np.array_equal(again["feat"], reduced["feat"])


def test_nifti_reader(tmp_path):
    data = np.arange(2 * 3 * 4, dtype=np.float32).reshape((2, 3, 4), order="F")
    header = bytearray(352)
    header[0:4] = struct.pack("<i", 348)
    header[40:56] = struct.pack("<8h", 3, 2, 3, 4, 1, 1, 1, 1)
    header[70:72] = struct.pack("<h", 16)
    header[76:108] = struct.pack("<8f", 1, 0.5, 0.5, 0.5, 0, 0, 0, 0)
    header[108:120] = struct.pack("<3f", 352, 1.0, 0.0)
    with gzip.open(tmp_path / "volume.nii.gz", "wb") as handle:
        handle.write(bytes(header) + data.tobytes(order="F"))
    loaded, voxel = load_nifti(tmp_path / "volume.nii.gz")
    assert loaded.shape == (2, 3, 4) and np.array_equal(loaded, data)
    assert voxel == pytest.approx((0.5, 0.5, 0.5))


def test_split_file_and_configuration():
    config = load_config()
    splits = Splits(resolve_repo_path(config["split"]["file"]), config["split"]["development_folds"],
                    config["split"]["confirmation_folds"])
    assert {d: len(splits.ids(d)) for d in config["datasets"]} == {"xden": 835, "allsides": 181, "ycb": 48}
    assert len(splits.development("xden")) == 499 and len(splits.confirmation("xden")) == 336
    assert not set(splits.development("xden")) & set(splits.confirmation("xden"))
    assert splits.ids("xden")[:3] == sorted(splits.ids("xden"), key=int)[:3]
    members = config["field"]["members"]
    assert [m["type"] for m in members] == ["tree", "neural"]
    from prism.density import FEATURE_GROUPS
    assert set(config["field"]["feature_groups"]) <= set(FEATURE_GROUPS)
    for name in config["datasets"]:
        assert load_dataset_config(name)["name"] == name
    assert DEFAULT_VIEWS == config["views"]
