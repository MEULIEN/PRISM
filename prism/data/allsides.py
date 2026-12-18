"""ALLSIDES scanned objects: USD packages to metric GLB files and weighed masses.

Reads ``<object>/simready_usd/`` (object USD with the mass, scan-mesh payloads,
textures); raw layout in docs/datasets.md. Requires ``usd-core`` (``pxr``).
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def read_mass_kg(raw_root, object_id: str) -> float:
    """Sum of the ``physics:mass`` attributes of the object's USD stage (weighed mass, kg)."""
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(Path(raw_root) / object_id / "simready_usd" / f"{object_id}.usd"), Usd.Stage.LoadAll)
    mass = 0.0
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.MassAPI):
            value = prim.GetAttribute("physics:mass").Get()
            if value:
                mass += float(value)
    return mass


def convert_object(raw_root, object_id: str, out_dir, lod: str = "lod01", max_texture: int = 1024) -> None:
    """Write ``mesh.glb`` (Y up, metres) from the scan meshes of one level of detail.

    UV coordinates are face-varying in the source, so vertices are duplicated
    per triangle corner. Albedo, roughness and metallic maps become a glTF
    metallic-roughness material.
    """
    from pxr import Usd, UsdGeom

    source = Path(raw_root) / object_id / "simready_usd"
    scene = trimesh.Scene()
    for payload in sorted(glob.glob(str(source / "payloads" / f"*_{lod}.usd"))):
        body = Path(payload).stem.split("_meshes_")[1].replace(f"_{lod}", "")
        stage = Usd.Stage.Open(payload)
        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            points = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
            corner_index = np.array(mesh.GetFaceVertexIndicesAttr().Get())
            if set(mesh.GetFaceVertexCountsAttr().Get()) != {3}:
                raise ValueError(f"{payload}: non-triangular faces")
            world = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            points = points @ world[:3, :3].T + world[:3, 3]
            primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
            uv = np.array(primvar.Get(), dtype=np.float64)
            uv_index = np.array(primvar.GetIndices()) if primvar.IsIndexed() else np.arange(len(uv))
            if primvar.GetInterpolation() != "faceVarying" or len(uv_index) != len(corner_index):
                raise ValueError(f"{payload}: unexpected UV layout")
            vertices = points[corner_index][:, [0, 2, 1]] * np.array([1, 1, -1])

            def texture(kind):
                return Image.open(source / "textures" / f"{object_id}_{body}_{lod}_{kind}.png")

            albedo = texture("albedo").convert("RGB")
            albedo.thumbnail((max_texture, max_texture))
            metallic_roughness = None
            try:
                roughness = texture("roughness").convert("L").resize(albedo.size)
                metallic = texture("metallic").convert("L").resize(albedo.size)
                metallic_roughness = Image.merge("RGB", (Image.new("L", albedo.size, 255), roughness, metallic))
            except FileNotFoundError:
                pass
            material = trimesh.visual.material.PBRMaterial(
                baseColorTexture=albedo, metallicRoughnessTexture=metallic_roughness,
                metallicFactor=1.0 if metallic_roughness else 0.0, roughnessFactor=1.0, doubleSided=True)
            scene.add_geometry(trimesh.Trimesh(
                vertices=vertices, faces=np.arange(len(vertices)).reshape(-1, 3),
                visual=trimesh.visual.TextureVisuals(uv=uv[uv_index], material=material), process=False),
                geom_name=body)
    if not scene.geometry:
        raise ValueError(f"{object_id}: no {lod} mesh")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    partial = out_dir / "mesh.glb.part"
    partial.write_bytes(scene.export(file_type="glb"))
    os.replace(partial, out_dir / "mesh.glb")
