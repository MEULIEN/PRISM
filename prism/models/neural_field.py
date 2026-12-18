"""Neural field: an MLP per-voxel density model trained through the physical integrals.

The network maps the feature vector of a voxel to a positive relative
density ``softplus(f(x) + b) + floor``. One optimisation step uses all solid
voxels of one object, so that the centre of mass and the inertia tensor of
the predicted field are differentiable functions of the weights. Loss of one
object (weighted by its registration IoU)::

    mean|d - y| + mean (d - y)^2
    + lambda_com     * |c(q) - c_ref| / bounding-box diagonal
    + lambda_inertia * ||I(q) - I_ref||_F / ||I_ref||_F

with ``d`` the predicted density relative to the object mean, ``y`` the
clipped reference, ``q = d / sum(d)`` the unit-mass field, ``c`` its centre
of mass and ``I`` its inertia tensor per unit mass about ``c``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

FEATURE_CLIP = 6e4


def to_half(features: np.ndarray) -> np.ndarray:
    """Half-precision storage of voxel features (as used for training)."""
    return np.clip(features, -FEATURE_CLIP, FEATURE_CLIP).astype(np.float16)


def build_mlp(n_inputs: int, hidden=(256, 256, 128)) -> nn.Sequential:
    layers = []
    width = n_inputs
    for h in hidden:
        layers += [nn.Linear(width, h), nn.SiLU()]
        width = h
    layers.append(nn.Linear(width, 1))
    return nn.Sequential(*layers)


def field_moments(q: torch.Tensor, xyz: torch.Tensor):
    """Centre of mass and inertia (per unit mass, about the CoM) of a unit-mass
    field given as a vector over voxels with centres ``xyz`` (differentiable)."""
    com = (q[:, None] * xyz).sum(dim=0)
    offset = xyz - com
    r2 = (offset ** 2).sum(dim=1)
    inertia = torch.eye(3, device=q.device) * (q * r2).sum() - torch.einsum("n,na,nb->ab", q, offset, offset)
    return com, inertia


class NeuralField:
    """Trainable neural density field.

    Parameters
    ----------
    feature_groups : list of str
        Names of the per-voxel feature groups, in column order.
    hidden : sequence of int
        Hidden layer widths (SiLU activations).
    lambda_com, lambda_inertia : float
        Weights of the centre-of-mass and inertia terms of the loss.
    epochs : int
        Passes over the training objects (one object per step).
    floor, output_bias : float
        Output is ``softplus(net + output_bias) + floor``.
    seed : int
        Seed of the object order; the weight initialisation uses ``init_seed``
        given to :meth:`fit`.
    """

    def __init__(self, feature_groups, hidden=(256, 256, 128), lambda_com: float = 20.0,
                 lambda_inertia: float = 3.0, epochs: int = 60, learning_rate: float = 1e-3,
                 max_learning_rate: float = 2e-3, weight_decay: float = 1e-4, grad_clip: float = 5.0,
                 floor: float = 0.02, output_bias: float = 0.55, target_clip: float = 8.0,
                 input_clip: float = 8.0, seed: int = 0, device: str | None = None):
        self.feature_groups = list(feature_groups)
        self.hidden = tuple(hidden)
        self.lambda_com = lambda_com
        self.lambda_inertia = lambda_inertia
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.max_learning_rate = max_learning_rate
        self.weight_decay = weight_decay
        self.grad_clip = grad_clip
        self.floor = floor
        self.output_bias = output_bias
        self.target_clip = target_clip
        self.input_clip = input_clip
        self.seed = seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net: nn.Sequential | None = None
        self.mean: torch.Tensor | None = None
        self.std: torch.Tensor | None = None

    def config(self) -> dict:
        return {"feature_groups": self.feature_groups, "hidden": list(self.hidden),
                "lambda_com": self.lambda_com, "lambda_inertia": self.lambda_inertia, "epochs": self.epochs,
                "learning_rate": self.learning_rate, "max_learning_rate": self.max_learning_rate,
                "weight_decay": self.weight_decay, "grad_clip": self.grad_clip, "floor": self.floor,
                "output_bias": self.output_bias, "target_clip": self.target_clip,
                "input_clip": self.input_clip, "seed": self.seed}

    def _forward(self, features: torch.Tensor) -> torch.Tensor:
        x = ((features.to(self.device).float() - self.mean) / self.std).clamp(-self.input_clip, self.input_clip)
        return nn.functional.softplus(self.net(x).squeeze(1) + self.output_bias) + self.floor

    def fit(self, items: list, init_seed: int | None = None, log=print) -> "NeuralField":
        """Train on a list of objects.

        Each item is a dict with
            X        (n_voxels, n_features) half-precision features of all solid voxels
            xyz      (n_voxels, 3) voxel centres in metres (grid frame)
            y        (n_voxels,) clipped relative reference density
            com      (3,) reference centre of mass (grid frame, metres)
            inertia  (3, 3) reference inertia per unit mass
            diagonal bounding-box diagonal (metres)
            iou      registration IoU (object weight)
        """
        torch.manual_seed(self.seed if init_seed is None else init_seed)
        rng = np.random.default_rng(self.seed)
        sample = torch.cat([torch.from_numpy(item["X"][::17]) for item in items]).float()
        self.mean = sample.mean(dim=0, keepdim=True).to(self.device)
        self.std = (sample.std(dim=0, keepdim=True) + 1e-6).to(self.device)
        self.net = build_mlp(sample.shape[1], self.hidden).to(self.device)

        optimiser = torch.optim.AdamW(self.net.parameters(), self.learning_rate, weight_decay=self.weight_decay)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, self.max_learning_rate,
                                                       total_steps=self.epochs * len(items))
        tensors = [self._to_tensors(item) for item in items]
        for epoch in range(self.epochs):
            totals = np.zeros(4)
            for k in rng.permutation(len(items)):
                t = tensors[k]
                d = self._forward(t["X"])
                d = d / d.mean()
                q = d / d.sum()
                com, inertia = field_moments(q, t["xyz"])
                voxel_loss = (d - t["y"]).abs().mean() + ((d - t["y"]) ** 2).mean()
                com_loss = torch.linalg.norm(com - t["com"]) / t["diagonal"]
                inertia_loss = torch.linalg.norm(inertia - t["inertia"]) / torch.linalg.norm(t["inertia"])
                loss = t["iou"] * (voxel_loss + self.lambda_com * com_loss + self.lambda_inertia * inertia_loss)
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip)
                optimiser.step()
                schedule.step()
                totals += [float(voxel_loss), float(com_loss), float(inertia_loss), 1]
            if log is not None and (epoch % 10 == 0 or epoch == self.epochs - 1):
                log(f"epoch {epoch}: voxel {totals[0] / totals[3]:.4f}  CoM {100 * totals[1] / totals[3]:.3f} %  "
                    f"inertia {totals[2] / totals[3]:.4f}")
        return self

    def _to_tensors(self, item: dict) -> dict:
        dev = self.device
        return {
            "X": torch.from_numpy(item["X"]),
            "xyz": torch.as_tensor(item["xyz"], dtype=torch.float32, device=dev),
            "y": torch.as_tensor(item["y"], dtype=torch.float32, device=dev),
            "com": torch.as_tensor(item["com"], dtype=torch.float32, device=dev),
            "inertia": torch.as_tensor(item["inertia"], dtype=torch.float32, device=dev),
            "diagonal": float(item["diagonal"]),
            "iou": float(item["iou"]),
        }

    @torch.no_grad()
    def predict_relative(self, features: np.ndarray) -> np.ndarray:
        """Positive relative density of each voxel (not normalised)."""
        self.net.eval()
        return self._forward(torch.from_numpy(to_half(features))).cpu().numpy()

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": self.config(), "net": {k: v.cpu() for k, v in self.net.state_dict().items()},
                    "mean": self.mean.cpu(), "std": self.std.cpu()}, path)

    @classmethod
    def load(cls, path, device: str | None = None) -> "NeuralField":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        obj = cls(device=device, **payload["config"])
        obj.mean = payload["mean"].to(obj.device)
        obj.std = payload["std"].to(obj.device)
        obj.net = build_mlp(obj.mean.shape[1], obj.hidden).to(obj.device)
        obj.net.load_state_dict(payload["net"])
        obj.net.eval()
        return obj
