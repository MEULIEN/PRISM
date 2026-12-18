"""Multi-view rendering of a textured mesh with pyrender (off-screen, EGL).

Ten views of 448 x 448 pixels on a white background (see ``views.py``), with
a fixed light rig that rotates with the camera: four directional lights
(key, fill, back, under), one point light next to the camera and ambient
light. pyrender has no image-based lighting, so mirror-like metals look
darker than under an environment map.

Requires ``pyrender`` and an EGL-capable OpenGL driver (optional dependency).
"""
from __future__ import annotations

import os

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import trimesh
from PIL import Image

from .views import DEFAULT_VIEWS, look_at, view_direction, view_parameters

_LIGHTS = [(1.0, 1.5, 1.0, 3.0), (-1.0, 0.8, 0.5, 1.5), (0.0, 1.0, -1.0, 1.5), (0.0, -1.0, 0.0, 0.6)]
_renderer = None


def load_scene(path) -> trimesh.Scene:
    """Load a mesh file as a scene (Y up, metres)."""
    scene = trimesh.load(str(path), force="scene", process=False)
    if not scene.geometry:
        raise ValueError(f"empty scene: {path}")
    return scene


def render_views(scene: trimesh.Scene, views: dict = DEFAULT_VIEWS) -> list:
    """Render the standard views; returns a list of ``PIL.Image`` (RGB)."""
    import pyrender

    global _renderer
    size = views["size"]
    if _renderer is None or _renderer.viewport_width != size:
        _renderer = pyrender.OffscreenRenderer(size, size)
    pr_scene = pyrender.Scene.from_trimesh_scene(scene, bg_color=[1.0, 1.0, 1.0, 1.0],
                                                 ambient_light=[views["ambient"]] * 3)
    bounds = scene.bounds
    centre = bounds.mean(axis=0)
    radius = max(np.linalg.norm(bounds[1] - bounds[0]) / 2, 1e-6)
    yfov = np.radians(views["yfov_deg"])
    images = []
    for azimuth, elevation, distance in view_parameters(bounds, views):
        eye = centre + view_direction(azimuth, elevation) * distance
        camera = pr_scene.add(pyrender.PerspectiveCamera(yfov=yfov, znear=distance / 100, zfar=distance * 10),
                              pose=look_at(eye, centre))
        a = np.radians(azimuth)
        rotation = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        lights = []
        for lx, ly, lz, intensity in _LIGHTS:
            direction = rotation @ np.array([lx, ly, lz])
            lights.append(pr_scene.add(pyrender.DirectionalLight(intensity=intensity),
                                       pose=look_at(centre + direction, centre)))
        lights.append(pr_scene.add(pyrender.PointLight(intensity=32.0 * radius * radius),
                                   pose=look_at(eye + np.array([0, radius, 0]), centre)))
        colour, depth = _renderer.render(pr_scene)
        image = colour[:, :, :3].copy()
        image[depth == 0] = 255
        images.append(Image.fromarray(image))
        pr_scene.remove_node(camera)
        for light in lights:
            pr_scene.remove_node(light)
    return images


def render_object(mesh_path, out_dir, views: dict = DEFAULT_VIEWS, quality: int = 95) -> None:
    """Render the views of a mesh file to ``out_dir/v00.jpg`` ... ``v09.jpg``."""
    os.makedirs(out_dir, exist_ok=True)
    for k, image in enumerate(render_views(load_scene(mesh_path), views)):
        image.save(os.path.join(out_dir, f"v{k:02d}.jpg"), quality=quality)
