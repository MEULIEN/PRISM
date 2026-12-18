"""Paired statistics over objects: sign-flip test, bootstrap interval, Holm correction."""
from __future__ import annotations

import numpy as np


def sign_flip_test(differences, n_permutations: int = 20000, seed: int = 0) -> float:
    """Two-sided paired sign-flip p-value of ``mean(differences) == 0``."""
    d = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_permutations, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float(((null >= abs(d.mean()) - 1e-15).sum() + 1) / (n_permutations + 1))


def bootstrap_ci(values, n_resamples: int = 10000, seed: int = 0, level: float = 0.95):
    """Mean and percentile bootstrap interval of the mean (resampling objects)."""
    d = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_resamples, len(d)))].mean(axis=1)
    alpha = (1.0 - level) / 2.0
    return float(d.mean()), float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def holm(p_values) -> np.ndarray:
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, k in enumerate(order):
        running = max(running, (len(p) - rank) * p[k])
        adjusted[k] = min(1.0, running)
    return adjusted


def paired_comparison(errors_a, errors_b, n_permutations: int = 20000, n_resamples: int = 10000,
                      seed: int = 0) -> dict:
    """Compare two systems on per-object errors (lower is better).

    Returns the mean difference ``a - b`` with its bootstrap interval, the
    sign-flip p-value, the standardised effect ``d_z`` and the relative
    difference of the means in percent of ``mean(b)``.
    """
    a = np.asarray(errors_a, dtype=float)
    b = np.asarray(errors_b, dtype=float)
    d = a - b
    mean, low, high = bootstrap_ci(d, n_resamples, seed)
    return {
        "diff": mean,
        "ci": [low, high],
        "p": sign_flip_test(d, n_permutations, seed),
        "dz": float(d.mean() / (d.std(ddof=1) + 1e-12)),
        "rel_pct": float(100.0 * d.mean() / np.mean(b)),
    }
