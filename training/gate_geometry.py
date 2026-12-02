"""Gate corner geometry and the fisheye projection of the simulated IMX219 camera (mirrors src/camera.rs)."""
import numpy as np

from tools.time_optimal_lap import GATES, NORMAL

LENS = (578.2587 / 1640., 578.5696 / 1232., 801.66187 / 1640., 618.0977 / 1232.,
        0.04393058, -0.00824081, 0.00355597, -0.00106689)
INNER = .75  # half of the 1.5 m aperture
TILT = 70.   # degrees, 2026 practice mount
# Corners in the gate frame (x along the travel direction, y to the left, z up), as seen when approaching:
# 0 top-left, 1 top-right, 2 bottom-right, 3 bottom-left.
CORNERS = np.array([[0., INNER, INNER], [0., -INNER, INNER], [0., -INNER, -INNER], [0., INNER, -INNER]])
SIDE = np.column_stack([-NORMAL[:, 1], NORMAL[:, 0], np.zeros(len(NORMAL))])
CORNER_WORLD = GATES[:, None, :3] + CORNERS[None, :, 0:1] * NORMAL[:, None] + CORNERS[None, :, 1:2] * SIDE[:, None] \
    + CORNERS[None, :, 2:3] * np.array([0., 0., 1.])  # (gates, 4, 3)


def rotation(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def camera_axes(position, quaternion, tilt=TILT):
    """Sensor position and the camera's right, up and forward axes in the world frame."""
    R = rotation(quaternion)
    s, c = np.sin(np.radians(tilt)), np.cos(np.radians(tilt))
    return position + R @ np.array([.12, 0., .02]), R @ np.array([0., -1., 0.]), R @ np.array([-s, 0., c]), R @ np.array([c, 0., s])


def project(points, sensor, right, up, forward, width, height):
    """World points (N, 3) to pixel (col, row) and a visibility flag (in front of the sensor, inside the image)."""
    fx, fy, cx, cy, k1, k2, k3, k4 = LENS
    d = np.asarray(points, float) - sensor
    x, y, z = d @ right, d @ up, d @ forward
    planar = np.hypot(x, y)
    angle = np.arctan2(planar, z)
    t = angle * angle
    radius = angle * (1 + t * (k1 + t * (k2 + t * (k3 + t * k4))))
    scale = np.where(planar > 1e-9, radius / np.maximum(planar, 1e-9), 0.)
    col = (cx + fx * x * scale) * width - .5
    row = (cy - fy * y * scale) * height - .5
    visible = (angle < np.radians(80.)) & (col >= 0) & (col < width) & (row >= 0) & (row < height)
    return np.column_stack([col, row]), visible


def gate_corners_in_image(state, width, height):
    """(gates, 4, 2) pixel corners and (gates, 4) visibility for a 13-element state (position, velocity, xyzw, rates)."""
    axes = camera_axes(np.asarray(state[:3], float), np.asarray(state[6:10], float))
    pixels, visible = project(CORNER_WORLD.reshape(-1, 3), *axes, width, height)
    return pixels.reshape(-1, 4, 2), visible.reshape(-1, 4)
