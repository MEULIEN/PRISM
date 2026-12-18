"""Assembly of the final pipeline: training data, ensemble members, inference.

The density-field model is an *ensemble* described in the configuration file
(``field.members``): each member is a per-voxel model (``type: tree`` or
``type: neural``) trained with several seeds. The seeds of a member are
averaged, the members are combined by a voxel-wise geometric mean and the
result is normalised to a unit-mass field on the filled solid. With the two
members of ``configs/final_pipeline.yaml`` this is the hybrid field.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .calibration.conformal import ErrorRadius, MassInterval
from .config import member_groups
from .data.store import ObjectData
from .density.field import geometric_mean, mean_field, unit_field
from .density.voxel_features import group_features, sample_voxels
from .models.mass import TwoStageMassModel
from .models.tree_field import TreeField
from .physical_properties.moments import physical_properties

MEMBER_TYPES = ("tree", "neural")


def union_groups(config: dict, members: list | None = None) -> list:
    """Feature groups needed by the listed members, in first-appearance order."""
    groups: list = []
    for member in members or config["field"]["members"]:
        for name in member_groups(config, member):
            if name not in groups:
                groups.append(name)
    return groups


def stack_groups(parts: dict, groups: list) -> np.ndarray:
    return np.hstack([parts[name] for name in groups])


def relative_density_target(reference: dict, w: np.ndarray, clip: float) -> np.ndarray:
    """Reference density of voxels ``w`` divided by the object mean, clipped to ``[0, clip]``."""
    rho = reference["rho"]
    values = rho.ravel()[w].astype(np.float64)
    return np.clip(values / rho[reference["solid"]].mean(), 0.0, clip)


def prepare_training_object(obj: ObjectData, config: dict, seeds, members: list) -> dict:
    """Features and targets of one training object for every requested member type.

    Returns a dict with
        tree    {seed: (features float32, target, iou)} for the sampled voxels
        neural  item dict for :meth:`NeuralField.fit` (all solid voxels, half precision)
    and the feature-group order ``groups`` shared by both.
    """
    from .models.neural_field import to_half

    field_cfg = config["field"]
    clip = float(field_cfg["target_clip"])
    groups = union_groups(config, members)
    ctx = obj.context(with_appearance="appearance" in groups)
    reference = obj.reference
    parts = group_features(ctx, groups)
    out = {"groups": groups, "widths": {g: parts[g].shape[1] for g in groups}, "tree": {}, "neural": None}

    tree_members = [m for m in members if m["type"] == "tree"]
    if tree_members:
        full = stack_groups(parts, groups)
        n_voxels = max(int(m.get("voxels_per_object", 1000)) for m in tree_members)
        for seed in seeds:
            picked = sample_voxels(ctx, n_voxels, seed, obj.object_id)
            rows = np.searchsorted(ctx.w_all, picked)
            out["tree"][seed] = (full[rows], relative_density_target(reference, picked, clip), reference["iou"])
    if any(m["type"] == "neural" for m in members):
        w = ctx.w_all
        xyz = (np.array(np.unravel_index(w, (ctx.n,) * 3)).T + 0.5) * ctx.pitch
        out["neural"] = {
            "X": to_half(stack_groups(parts, groups)),
            "xyz": xyz.astype(np.float32),
            "y": relative_density_target(reference, w, clip).astype(np.float32),
            "com": reference["com"],
            "inertia": reference["inertia"],
            "diagonal": reference["diagonal"],
            "iou": reference["iou"],
        }
    obj.release()
    return out


def _columns(groups: list, widths: dict, wanted: list) -> np.ndarray:
    """Column indices of the ``wanted`` groups inside a matrix stacked in ``groups`` order."""
    start, slices = 0, {}
    for name in groups:
        slices[name] = np.arange(start, start + widths[name])
        start += widths[name]
    return np.concatenate([slices[name] for name in wanted])


def build_member(config: dict, member: dict, seed: int, device: str | None = None):
    """Instantiate an untrained ensemble member from its configuration entry."""
    field_cfg = config["field"]
    groups = member_groups(config, member)
    common = {"feature_groups": groups, "target_clip": float(field_cfg["target_clip"]),
              "floor": float(field_cfg["floor"]), "seed": seed}
    if member["type"] == "tree":
        return TreeField(voxels_per_object=int(member.get("voxels_per_object", 1000)),
                         weight_by_iou=bool(member.get("weight_by_iou", True)),
                         boosting=member.get("boosting"), **common)
    if member["type"] == "neural":
        from .models.neural_field import NeuralField

        keys = ("hidden", "lambda_com", "lambda_inertia", "epochs", "learning_rate", "max_learning_rate",
                "weight_decay", "grad_clip", "output_bias")
        return NeuralField(device=device, **{k: member[k] for k in keys if k in member}, **common)
    raise ValueError(f"unknown member type '{member['type']}' (expected one of {MEMBER_TYPES})")


def checkpoint_path(run_dir, member: dict, seed: int) -> Path:
    suffix = "joblib" if member["type"] == "tree" else "pt"
    return Path(run_dir) / "field" / member["name"] / f"seed{seed}.{suffix}"


def train_field(config: dict, objects: list, run_dir, seeds=None, members: list | None = None,
                init_tag: int = 9, device: str | None = None, log=print) -> None:
    """Train every member / seed that has no checkpoint yet in ``run_dir``.

    ``init_tag`` distinguishes the weight initialisation of the neural member
    between training sets: its torch seed is ``100 * seed + init_tag``
    (the held-out fold for out-of-fold models, 9 for a model trained on all
    development objects).
    """
    seeds = list(config["seeds"] if seeds is None else seeds)
    members = list(members or config["field"]["members"])
    todo = [(m, s) for m in members for s in seeds if not checkpoint_path(run_dir, m, s).exists()]
    if not todo:
        log("field: all checkpoints exist")
        return
    todo_members = [m for m in members if any(m is t for t, _ in todo)]
    log(f"field: computing voxel features of {len(objects)} training objects")
    prepared = [prepare_training_object(o, config, seeds, todo_members) for o in objects]
    groups, widths = prepared[0]["groups"], prepared[0]["widths"]
    for member, seed in todo:
        columns = _columns(groups, widths, member_groups(config, member))
        model = build_member(config, member, seed, device)
        if member["type"] == "tree":
            n = model.voxels_per_object
            features = np.concatenate([p["tree"][seed][0][:n][:, columns] for p in prepared])
            target = np.concatenate([p["tree"][seed][1][:n] for p in prepared])
            weight = np.concatenate([np.full(len(p["tree"][seed][1][:n]), p["tree"][seed][2]) for p in prepared])
            model.fit(features, target, weight)
        else:
            items = [dict(p["neural"], X=np.ascontiguousarray(p["neural"]["X"][:, columns])) for p in prepared]
            model.fit(items, init_seed=100 * seed + init_tag, log=log)
        model.save(checkpoint_path(run_dir, member, seed))
        log(f"field: trained {member['name']} seed {seed}")


def train_mass(table: dict, run_dir, datasets) -> TwoStageMassModel:
    """Fit the pooled mass model on a table and save it to ``run_dir/mass_model.npz``."""
    model = TwoStageMassModel(datasets).fit(table)
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    model.save(Path(run_dir) / "mass_model.npz")
    return model


class FieldEnsemble:
    """Trained members of the density-field model, loaded from a run directory."""

    def __init__(self, config: dict, models: dict):
        self.config = config
        self.models = models
        self.members = [m for m in config["field"]["members"] if m["name"] in models]
        combine = config["field"].get("combine", "geometric_mean")
        if combine != "geometric_mean":
            raise ValueError(f"field.combine = '{combine}' is not supported (only 'geometric_mean')")

    @classmethod
    def load(cls, run_dir, config: dict, seeds=None, device: str | None = None) -> "FieldEnsemble":
        """Load every checkpoint found for the configured members (and seeds)."""
        seeds = list(config["seeds"] if seeds is None else seeds)
        models = {}
        for member in config["field"]["members"]:
            paths = [checkpoint_path(run_dir, member, s) for s in seeds]
            paths = [p for p in paths if p.exists()]
            if not paths:
                continue
            if member["type"] == "tree":
                models[member["name"]] = [TreeField.load(p) for p in paths]
            else:
                from .models.neural_field import NeuralField

                models[member["name"]] = [NeuralField.load(p, device=device) for p in paths]
        if not models:
            raise FileNotFoundError(f"no field checkpoint below {Path(run_dir) / 'field'}")
        return cls(config, models)

    def predict(self, obj: ObjectData) -> dict:
        """Unit-mass fields of one object.

        Returns ``{member name: seed-averaged field, ..., "combined": final field}``;
        every field is an (n, n, n) float64 volume that sums to one.
        """
        groups = union_groups(self.config, self.members)
        ctx = obj.context(with_appearance="appearance" in groups)
        parts = group_features(ctx, groups)
        shape = (ctx.n,) * 3
        fields = {}
        for member in self.members:
            features = stack_groups(parts, member_groups(self.config, member))
            per_seed = []
            for model in self.models[member["name"]]:
                relative = model.predict_relative(features)
                volume = np.zeros(ctx.n ** 3, dtype=np.float32)
                volume[ctx.w_all] = relative / relative.sum()
                per_seed.append(volume.reshape(shape))
            fields[member["name"]] = mean_field(per_seed)
        if len(fields) == 1:
            combined = next(iter(fields.values()))
        else:
            combined = geometric_mean(list(fields.values()))
        fields["combined"] = unit_field(combined, ctx.solid)
        return fields


def predict_mass_ln(model: TwoStageMassModel, obj: ObjectData, embedding_source: str = "auto") -> float:
    """Natural log of the predicted mass (kg) of one object."""
    table = {"descriptors": obj.descriptors[None], "embedding": obj.mass_embedding(embedding_source)[None],
             "ln_volume": np.array([obj.ln_volume()]), "dataset": np.array([obj.dataset])}
    return float(model.predict(table)[0])


def predict_object(obj: ObjectData, ensemble: FieldEnsemble, mass_model: TwoStageMassModel | None = None,
                   mass_kg: float | None = None, calibration: dict | None = None,
                   embedding_source: str = "auto") -> dict:
    """Full prediction for one object: fields, mass, centre of mass, inertia tensor.

    The mass comes from ``mass_model`` unless ``mass_kg`` is given (for
    example a weighed mass). ``calibration`` (see :func:`load_calibration`)
    adds the conformal sets.
    """
    fields = ensemble.predict(obj)
    if mass_kg is None:
        if mass_model is None:
            raise ValueError("either a mass model or a mass is needed")
        mass_kg = float(np.exp(predict_mass_ln(mass_model, obj, embedding_source)))
    grid = obj.grid
    voxel_inertia = bool(ensemble.config.get("physical_properties", {}).get("voxel_inertia", False))
    props = physical_properties(fields["combined"], mass_kg, grid["pitch"], grid["origin"], voxel_inertia)
    result = {"object_id": obj.object_id, "dataset": obj.dataset, "fields": fields, **props}
    if calibration:
        diagonal = float(np.linalg.norm(grid["extents"]))
        sets = {}
        if "mass" in calibration and obj.dataset in calibration["mass"].log_factor:
            low, high = calibration["mass"].interval(float(np.log(mass_kg)), obj.dataset)
            sets["mass_interval_kg"] = [low, high]
        if "com" in calibration:
            sets["com_radius_m"] = calibration["com"].radius / 100.0 * diagonal
        if "inertia" in calibration:
            sets["inertia_log_ratio_bound"] = calibration["inertia"].radius
        result["conformal"] = sets
    return result


def save_calibration(path, mass: MassInterval | None = None, com: ErrorRadius | None = None,
                     inertia: ErrorRadius | None = None) -> None:
    payload = {name: obj.to_dict() for name, obj in (("mass", mass), ("com", com), ("inertia", inertia)) if obj}
    Path(path).write_text(json.dumps(payload, indent=1))


def load_calibration(path) -> dict:
    """``{"mass": MassInterval, "com": ErrorRadius, "inertia": ErrorRadius}`` (keys that were saved)."""
    payload = json.loads(Path(path).read_text())
    out = {}
    if "mass" in payload:
        out["mass"] = MassInterval.from_dict(payload["mass"])
    for name in ("com", "inertia"):
        if name in payload:
            out[name] = ErrorRadius.from_dict(payload[name])
    return out


def result_to_json(result: dict) -> dict:
    """JSON-serialisable summary of :func:`predict_object` (without the volumes)."""
    out = {
        "object_id": result["object_id"],
        "dataset": result["dataset"],
        "mass_kg": result["mass_kg"],
        "com_m": [float(x) for x in result["com_m"]],
        "inertia_kg_m2": [[float(x) for x in row] for row in result["inertia_kg_m2"]],
        "principal_moments_kg_m2": [float(x) for x in result["principal_moments_kg_m2"]],
        "frame": "mesh frame (metres); inertia about the centre of mass, mesh axes",
    }
    if "conformal" in result:
        out["conformal"] = result["conformal"]
    return out
