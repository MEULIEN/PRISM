"""PCA of the lifted appearance features.

The PCA is fitted without labels on a random sample of visible surface
voxels of the development objects, and every component is divided by the
standard deviation of the first one. Surface voxels seen by no view get a
zero vector.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


class AppearancePCA:
    """PCA projection of lifted features to ``n_components`` dimensions."""

    def __init__(self, n_components: int = 128, samples_per_object: int = 300, seed: int = 0):
        self.n_components = n_components
        self.samples_per_object = samples_per_object
        self.seed = seed
        self.mean = None
        self.components = None
        self.scale = None

    def fit(self, lifted_objects) -> "AppearancePCA":
        """Fit on an iterable of lifted-feature dicts (``feat``, ``nvis``), in a fixed object order."""
        rng = np.random.default_rng(self.seed)
        samples = []
        for lifted in lifted_objects:
            feat = lifted["feat"][lifted["nvis"] > 0]
            pick = rng.choice(len(feat), min(self.samples_per_object, len(feat)), replace=False)
            samples.append(feat[pick].astype(np.float32))
        pca = PCA(self.n_components, random_state=self.seed).fit(np.concatenate(samples))
        self.mean = pca.mean_.astype(np.float32)
        self.components = pca.components_.astype(np.float32)
        self.scale = float(np.sqrt(pca.explained_variance_[0]))
        return self

    def transform(self, lifted: dict) -> dict:
        """Reduce one object: returns ``idx``, ``feat`` (n_surface, K) float16, ``nvis``."""
        reduced = (lifted["feat"].astype(np.float32) - self.mean) @ self.components.T / self.scale
        reduced[lifted["nvis"] == 0] = 0
        return {"idx": lifted["idx"], "feat": reduced.astype(np.float16), "nvis": lifted["nvis"]}

    def save(self, path) -> None:
        np.savez(path, mean=self.mean, components=self.components, scale=self.scale,
                 samples_per_object=self.samples_per_object, seed=self.seed)

    @classmethod
    def load(cls, path) -> "AppearancePCA":
        with np.load(path) as z:
            obj = cls(int(z["components"].shape[0]), int(z["samples_per_object"]), int(z["seed"]))
            obj.mean, obj.components, obj.scale = z["mean"], z["components"], float(z["scale"])
        return obj
