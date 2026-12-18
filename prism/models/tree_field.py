"""Tree field: gradient-boosted per-voxel regressor of the relative density.

Each voxel of the filled solid is one sample. The target is the reference
density divided by the mean reference density of the object, clipped to
``[0, target_clip]``. Training uses a fixed random sample of voxels per
object; each object can be weighted by its registration IoU. The prediction
is floored at ``floor`` and normalised to a unit-mass field by the caller.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

DEFAULT_BOOSTING = {"max_iter": 400, "learning_rate": 0.06, "max_leaf_nodes": 24,
                    "min_samples_leaf": 40, "l2_regularization": 1.0}


class TreeField:
    """Per-voxel histogram gradient boosting model.

    Parameters
    ----------
    feature_groups : list of str
        Names of the per-voxel feature groups, in column order.
    voxels_per_object : int
        Number of training voxels drawn per object.
    target_clip : float
        Upper clip of the relative-density target.
    floor : float
        Lower bound of the predicted relative density.
    weight_by_iou : bool
        Weight every training voxel by the registration IoU of its object.
    seed : int
        ``random_state`` of the booster and seed of the voxel sample.
    boosting : dict
        Overrides of ``DEFAULT_BOOSTING``.
    loss, quantile
        ``loss="quantile"`` with ``quantile=0.1`` / ``0.9`` gives the
        per-voxel interval models of the uncertainty diagnostic.
    """

    def __init__(self, feature_groups, voxels_per_object: int = 1000, target_clip: float = 8.0,
                 floor: float = 0.02, weight_by_iou: bool = True, seed: int = 0, boosting: dict | None = None,
                 loss: str = "squared_error", quantile: float | None = None):
        self.feature_groups = list(feature_groups)
        self.voxels_per_object = voxels_per_object
        self.target_clip = target_clip
        self.floor = floor
        self.weight_by_iou = weight_by_iou
        self.seed = seed
        self.boosting = dict(DEFAULT_BOOSTING, **(boosting or {}))
        self.loss = loss
        self.quantile = quantile
        self.model = None

    def fit(self, features: np.ndarray, target: np.ndarray, sample_weight: np.ndarray | None = None) -> "TreeField":
        """Fit on stacked voxel features ``(n_voxels_total, n_features)``."""
        extra = {"quantile": self.quantile} if self.loss == "quantile" else {}
        self.model = HistGradientBoostingRegressor(loss=self.loss, random_state=self.seed, **self.boosting, **extra)
        self.model.fit(features, target, sample_weight=sample_weight if self.weight_by_iou else None)
        return self

    def predict_raw(self, features: np.ndarray) -> np.ndarray:
        """Unfloored model output (used for the quantile models)."""
        return self.model.predict(features)

    def predict_relative(self, features: np.ndarray) -> np.ndarray:
        """Relative density of each voxel, floored at ``floor``."""
        return np.maximum(self.model.predict(features), self.floor)

    def save(self, path) -> None:
        """Serialise with joblib (a pickle: load it only with the scikit-learn
        version it was written with, and only from a trusted source)."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"config": self.config(), "model": self.model}, path, compress=3)

    def config(self) -> dict:
        return {"feature_groups": self.feature_groups, "voxels_per_object": self.voxels_per_object,
                "target_clip": self.target_clip, "floor": self.floor, "weight_by_iou": self.weight_by_iou,
                "seed": self.seed, "boosting": self.boosting, "loss": self.loss, "quantile": self.quantile}

    @classmethod
    def load(cls, path) -> "TreeField":
        payload = joblib.load(path)
        obj = cls(**payload["config"])
        obj.model = payload["model"]
        return obj
