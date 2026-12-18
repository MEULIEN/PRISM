"""Mass model: pooled two-stage ridge regression in log space.

    ln m = ln V_filled + f(descriptors, dataset indicator) + g(image embedding)

``f`` is a ridge regression of the log bulk density on the standardised 28
object descriptors and a one-hot dataset indicator. ``g`` is a ridge
regression of the *out-of-fold residual* of ``f`` on the image embedding
(photograph when the dataset has one, mean of the rendered views otherwise).
The ridge penalty is chosen by efficient leave-one-out (``RidgeCV``); there is
no tuned hyper-parameter. One model is fitted for all datasets together.

A *table* is a dict of aligned arrays:
    descriptors (n, 28), embedding (n, D), ln_volume (n,), dataset (n,) str,
    ln_mass (n,) [training only], fold (n,) [cross-fitting only]
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ALPHAS = np.logspace(-1, 4, 16)


def make_ridge():
    """Standardisation followed by ridge regression with leave-one-out penalty selection."""
    return make_pipeline(StandardScaler(), RidgeCV(ALPHAS))


def inner_out_of_fold(features: np.ndarray, target: np.ndarray, seed: int = 0, n_folds: int = 5) -> np.ndarray:
    """Out-of-fold ridge predictions on a random ``n_folds`` partition of the training set."""
    n = len(target)
    fold = np.random.default_rng(seed).permutation(n) % n_folds
    out = np.zeros(n)
    for k in range(n_folds):
        out[fold == k] = make_ridge().fit(features[fold != k], target[fold != k]).predict(features[fold == k])
    return out


def concat_tables(tables: list) -> dict:
    """Stack per-dataset tables (keys present in all of them)."""
    keys = set(tables[0]).intersection(*[set(t) for t in tables[1:]])
    return {k: np.concatenate([np.asarray(t[k]) for t in tables]) for k in keys}


def subset(table: dict, mask) -> dict:
    return {k: np.asarray(v)[mask] for k, v in table.items()}


class TwoStageMassModel:
    """Pooled two-stage ridge mass model.

    Parameters
    ----------
    datasets : sequence of str
        Names used for the one-hot dataset indicator (fixed order).
    use_embedding : bool
        Without the second stage the model is the geometry-only baseline.
    seed : int
        Seed of the inner partition that produces the stage-1 residuals.
    """

    def __init__(self, datasets=("xden", "allsides", "ycb"), use_embedding: bool = True, seed: int = 0):
        self.datasets = tuple(datasets)
        self.use_embedding = use_embedding
        self.seed = seed
        self.stage1 = None
        self.stage2 = None

    def _stage1_inputs(self, table: dict) -> np.ndarray:
        dataset = np.asarray(table["dataset"])
        indicator = np.stack([(dataset == name).astype(float) for name in self.datasets], axis=1)
        return np.hstack([np.asarray(table["descriptors"], dtype=float), indicator])

    def fit(self, table: dict) -> "TwoStageMassModel":
        residual = np.asarray(table["ln_mass"], dtype=float) - np.asarray(table["ln_volume"], dtype=float)
        x1 = self._stage1_inputs(table)
        self.stage1 = make_ridge().fit(x1, residual)
        if self.use_embedding:
            residual = residual - inner_out_of_fold(x1, residual, self.seed)
            self.stage2 = make_ridge().fit(np.asarray(table["embedding"]), residual)
        return self

    def predict(self, table: dict) -> np.ndarray:
        """Natural log of the predicted mass in kilograms."""
        out = self.stage1.predict(self._stage1_inputs(table)) + np.asarray(table["ln_volume"], dtype=float)
        if self.use_embedding:
            out = out + self.stage2.predict(np.asarray(table["embedding"]))
        return out

    def save(self, path) -> None:
        """Store the fitted coefficients in a plain ``.npz`` file (no pickle)."""
        arrays = {"datasets": np.array(self.datasets), "use_embedding": self.use_embedding, "seed": self.seed}
        for name, stage in (("stage1", self.stage1), ("stage2", self.stage2)):
            if stage is None:
                continue
            scaler, ridge = stage[0], stage[1]
            arrays.update({f"{name}_mean": scaler.mean_, f"{name}_scale": scaler.scale_,
                           f"{name}_coef": ridge.coef_, f"{name}_intercept": ridge.intercept_,
                           f"{name}_alpha": ridge.alpha_})
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path) -> "TwoStageMassModel":
        with np.load(path) as z:
            obj = cls([str(d) for d in z["datasets"]], bool(z["use_embedding"]), int(z["seed"]))
            obj.stage1 = _LinearStage(z, "stage1")
            obj.stage2 = _LinearStage(z, "stage2") if "stage2_coef" in z.files else None
        return obj


class _LinearStage:
    """Fitted standardise-then-linear map restored from saved coefficients."""

    def __init__(self, arrays, name: str):
        self.mean = arrays[f"{name}_mean"]
        self.scale = arrays[f"{name}_scale"]
        self.coef = arrays[f"{name}_coef"]
        self.intercept = float(arrays[f"{name}_intercept"])
        self.alpha = float(arrays[f"{name}_alpha"])

    def predict(self, features: np.ndarray) -> np.ndarray:
        return ((np.asarray(features, dtype=float) - self.mean) / self.scale) @ self.coef + self.intercept


def cross_fit(table: dict, folds, make_model=TwoStageMassModel) -> np.ndarray:
    """Out-of-fold ln-mass predictions: for each fold, fit on the other listed folds.

    Objects whose fold is not in ``folds`` get NaN.
    """
    fold = np.asarray(table["fold"])
    pred = np.full(len(fold), np.nan)
    for k in folds:
        test = fold == k
        train = ~test & np.isin(fold, folds)
        pred[test] = make_model().fit(subset(table, train)).predict(subset(table, test))
    return pred


def hold_out(table: dict, train_folds, test_folds, make_model=TwoStageMassModel):
    """Fit on ``train_folds`` and predict ``test_folds``; returns (model, predictions with NaN elsewhere)."""
    fold = np.asarray(table["fold"])
    model = make_model().fit(subset(table, np.isin(fold, train_folds)))
    pred = np.full(len(fold), np.nan)
    test = np.isin(fold, test_folds)
    pred[test] = model.predict(subset(table, test))
    return model, pred
