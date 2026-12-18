"""Learned components: mass model, tree field, neural field.

``NeuralField`` needs PyTorch and is imported lazily so that the mass model
and the tree field work without it.
"""
from .mass import TwoStageMassModel, cross_fit, hold_out
from .tree_field import TreeField

__all__ = ["TwoStageMassModel", "cross_fit", "hold_out", "TreeField", "NeuralField"]


def __getattr__(name):
    if name == "NeuralField":
        from .neural_field import NeuralField
        return NeuralField
    raise AttributeError(name)
