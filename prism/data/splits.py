"""Object-level folds.

The split file assigns every object of every dataset to one of five folds
(near-duplicate objects share a fold). Folds 0-2 are the *development*
objects (all design decisions, out-of-fold predictions, calibration), folds
3-4 the *confirmation* objects (scored once with models trained on the
development objects only).
"""
from __future__ import annotations

import json
from pathlib import Path


def _sort_key(object_id: str):
    return (0, int(object_id), "") if object_id.isdigit() else (1, 0, object_id)


class Splits:
    """Fold assignment of the objects of all datasets."""

    def __init__(self, path, development_folds=(0, 1, 2), confirmation_folds=(3, 4)):
        self.path = Path(path)
        self.folds = json.loads(self.path.read_text())["folds"]
        self.development_folds = tuple(development_folds)
        self.confirmation_folds = tuple(confirmation_folds)

    def ids(self, dataset: str, folds=None) -> list:
        """Object ids of a dataset (numeric ids in numeric order), optionally restricted to some folds."""
        table = self.folds[dataset]
        ids = sorted(table, key=_sort_key)
        return ids if folds is None else [i for i in ids if table[i] in folds]

    def fold(self, dataset: str, object_id: str) -> int:
        return self.folds[dataset][object_id]

    def development(self, dataset: str) -> list:
        return self.ids(dataset, self.development_folds)

    def confirmation(self, dataset: str) -> list:
        return self.ids(dataset, self.confirmation_folds)
