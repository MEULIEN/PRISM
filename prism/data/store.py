"""Per-object store of pre-processed inputs.

Objects live in ``<data root>/processed/<dataset>/<object id>/`` (file list in
docs/datasets.md, "Processed layout"). One such *object directory* is all the
models need; the bundled example in ``examples/`` is one.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..density.voxel_features import VoxelContext
from ..evaluation.metrics import build_reference
from ..preprocessing.descriptors import LN_FILLED_VOLUME
from ..preprocessing.voxelize import load_grid


def _load_npz(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


@dataclass
class ObjectData:
    """Lazy view on one object directory."""

    directory: Path
    object_id: str
    dataset: str = ""
    appearance_components: int = 128
    _cache: dict = field(default_factory=dict, repr=False)

    def path(self, name: str) -> Path:
        return self.directory / name

    def has(self, name: str) -> bool:
        return self.path(name).exists()

    def _get(self, key, loader):
        if key not in self._cache:
            self._cache[key] = loader()
        return self._cache[key]

    @property
    def grid(self) -> dict:
        return self._get("grid", lambda: load_grid(self.path("grid.npz")))

    @property
    def descriptors(self) -> np.ndarray:
        return self._get("descriptors", lambda: _load_npz(self.path("descriptors.npz"))["values"])

    @property
    def appearance(self) -> dict:
        name = f"appearance_pca{self.appearance_components}.npz"
        return self._get("appearance", lambda: _load_npz(self.path(name)))

    @property
    def embedding(self) -> dict:
        return self._get("embedding", lambda: _load_npz(self.path("embedding.npz")))

    @property
    def labels(self) -> dict:
        return self._get("labels", lambda: json.loads(self.path("labels.json").read_text()))

    @property
    def reference(self) -> dict:
        """Scoring reference (XDen-1K): see ``evaluation.metrics.build_reference``."""
        return self._get("reference", lambda: build_reference(self.grid, _load_npz(self.path("reference.npz"))))

    def context(self, with_appearance: bool = True) -> VoxelContext:
        """Voxel context for the feature groups (not cached: it holds several volumes)."""
        return VoxelContext(self.grid, self.descriptors, self.appearance if with_appearance else None,
                            extras={"object_dir": self.directory})

    def ln_volume(self) -> float:
        """Natural log of the filled volume (m^3), the volume term of the mass model."""
        return float(self.descriptors[LN_FILLED_VOLUME])

    def mass_embedding(self, source: str = "auto") -> np.ndarray:
        """Image embedding used by the mass model: ``photo``, ``render`` or ``auto``
        (photograph when the object has one)."""
        emb = self.embedding
        if source == "auto":
            source = "photo" if "photo" in emb else "render"
        return emb[source].astype(np.float32)

    def release(self) -> None:
        """Drop cached arrays."""
        self._cache.clear()


class ObjectStore:
    """Processed objects of one dataset below a data root."""

    def __init__(self, data_root, dataset: str, appearance_components: int = 128):
        self.data_root = Path(data_root)
        self.dataset = dataset
        self.appearance_components = appearance_components
        self.root = self.data_root / "processed" / dataset

    def object_dir(self, object_id: str) -> Path:
        return self.root / str(object_id)

    def get(self, object_id: str) -> ObjectData:
        return ObjectData(self.object_dir(object_id), str(object_id), self.dataset, self.appearance_components)

    def ids(self) -> list:
        """Ids of all object directories that exist."""
        if not self.root.exists():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir())

    def complete_ids(self, ids, files) -> list:
        """Subset of ``ids`` whose directory holds every file of ``files``."""
        return [i for i in ids if all((self.object_dir(i) / f).exists() for f in files)]

    def pca_path(self, components: int | None = None) -> Path:
        return self.data_root / "processed" / f"appearance_pca{components or self.appearance_components}.npz"


def mass_table(objects: list, folds: dict | None = None, embedding_source: str = "auto",
               with_labels: bool = True) -> dict:
    """Mass-model table (see ``models.mass``) for a list of :class:`ObjectData`."""
    table = {
        "ids": np.array([o.object_id for o in objects]),
        "dataset": np.array([o.dataset for o in objects]),
        "descriptors": np.array([o.descriptors for o in objects], dtype=float),
        "embedding": np.array([o.mass_embedding(embedding_source) for o in objects]),
        "ln_volume": np.array([o.ln_volume() for o in objects]),
    }
    if with_labels:
        table["ln_mass"] = np.log([float(o.labels["mass_kg"]) for o in objects])
    if folds is not None:
        table["fold"] = np.array([folds[o.dataset][o.object_id] for o in objects])
    for o in objects:
        o.release()
    return table
