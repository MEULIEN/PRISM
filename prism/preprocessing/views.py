"""Camera poses of the ten standard views.

Eight orbit views (azimuth 0 to 315 degrees in steps of 45, elevation
alternating between 20 and 40 degrees) frame the bounding sphere; two
close-up views (azimuth 30 and 210, elevation 25) are taken from 0.55 times
that distance. The same poses are used for rendering and for projecting the
surface voxels back into the images (appearance lifting).
"""
from __future__ import annotations

import numpy as np

DEFAULT_VIEWS = {"size": 448, "orbit_az": [0, 45, 90, 135, 180, 225, 270, 315], "orbit_el": [20, 40],
                 "close_az": [30, 210], "close_el": 25, "close_factor": 0.55, "yfov_deg": 30, "ambient": 0.35}


def look_at(eye: np.ndarray, target: np.ndarray, up=np.array([0.0, 1.0, 0.0])) -> np.ndarray:
    """Camera-to-world pose (4 x 4, OpenGL convention: the camera looks along -Z)."""
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    if abs(np.dot(forward, up)) > 0.99:
        up = np.array([0.0, 0.0, 1.0])
    side = np.cross(forward, up)
    side /= np.linalg.norm(side)
    true_up = np.cross(side, forward)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = side, true_up, -forward, eye
    return pose


def view_parameters(bounds: np.ndarray, views: dict = DEFAULT_VIEWS) -> list:
    """List of ``(azimuth_deg, elevation_deg, distance)`` for the scene bounds (2 x 3)."""
    radius = max(np.linalg.norm(bounds[1] - bounds[0]) / 2, 1e-6)
    yfov = np.radians(views["yfov_deg"])
    distance = radius / np.sin(yfov / 2) * 1.05
    params = [(az, views["orbit_el"][k % 2], distance) for k, az in enumerate(views["orbit_az"])]
    params += [(az, views["close_el"], distance * views["close_factor"]) for az in views["close_az"]]
    return params


def view_direction(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    a, e = np.radians(azimuth_deg), np.radians(elevation_deg)
    return np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])


def camera_poses(bounds: np.ndarray, views: dict = DEFAULT_VIEWS) -> list:
    """Camera-to-world poses of the standard views for the scene bounds (2 x 3)."""
    centre = bounds.mean(axis=0)
    return [look_at(centre + view_direction(az, el) * dist, centre) for az, el, dist in view_parameters(bounds, views)]


def project(points: np.ndarray, pose: np.ndarray, size: int, yfov_deg: float):
    """Project world points into a view.

    Returns pixel coordinates ``u`` (right), ``v`` (down), the depth ``z``
    along the viewing direction and the focal length in pixels.
    """
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    z = -camera[:, 2]
    focal = (size / 2) / np.tan(np.radians(yfov_deg) / 2)
    u = size / 2 + focal * camera[:, 0] / z
    v = size / 2 - focal * camera[:, 1] / z
    return u, v, z, focal
