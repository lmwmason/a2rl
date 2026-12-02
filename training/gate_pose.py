"""Camera pose from detected gate corners: match to the known gate map, then least-squares reprojection (fisheye)."""
import numpy as np
from scipy.optimize import least_squares

from training import gate_geometry as gg
from training.gate_detector import INPUT

WIDTH, HEIGHT = INPUT


def rodrigues(w):
    angle = np.linalg.norm(w)
    if angle < 1e-9:
        return np.eye(3)
    k = w / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def project_world(points, position, rotation):
    """Project world points for a camera at `position` whose body rotation is `rotation` (body to world)."""
    s, c = np.sin(np.radians(gg.TILT)), np.cos(np.radians(gg.TILT))
    sensor = position + rotation @ np.array([.12, 0., .02])
    return gg.project(points, sensor, rotation @ np.array([0., -1., 0.]), rotation @ np.array([-s, 0., c]),
                      rotation @ np.array([c, 0., s]), WIDTH, HEIGHT)


def associate(peaks, position, rotation, radius=14., use_id=False):
    """Match detections (corner id, x, y, score) to map corners projected from the predicted pose.

    The detector's corner id is unreliable seen from behind or edge-on, so by default a detection is matched to the
    nearest projected map corner of any id. Each map corner is used once, strongest detections first, and a gate
    contributes at most one detection per corner.
    """
    pixels, visible = project_world(gg.CORNER_WORLD.reshape(-1, 3), position, rotation)
    pixels, visible = pixels.reshape(-1, 4, 2), visible.reshape(-1, 4)
    pairs, used = [], set()
    for corner, x, y, score in sorted(peaks, key=lambda p: -p[3]):
        distance = np.hypot(pixels[..., 0] - x, pixels[..., 1] - y)
        distance[~visible] = np.inf
        if use_id:
            keep = np.full(distance.shape, np.inf)
            keep[:, int(corner)] = distance[:, int(corner)]
            distance = keep
        gate, k = np.unravel_index(np.argmin(distance), distance.shape)
        if distance[gate, k] <= radius and (gate, k) not in used:
            used.add((gate, k))
            pairs.append((int(gate), int(k), x, y, score))
    return pairs


def solve_pose(pairs, position, rotation, prior_sigma=(3., .5), pixel_sigma=1.):
    """Refine the pose by minimizing reprojection error over matched corners.

    The state is position (3) and a rotation vector (3) applied on the predicted rotation, regularized by a weak prior so
    that a poorly constrained direction stays near the prediction. Returns (position, rotation, covariance (6x6, position
    then world-frame rotation), rms reprojection error in pixels), or None when fewer than 4 corners match.
    """
    if len(pairs) < 4:
        return None
    world = np.array([gg.CORNER_WORLD[g, k] for g, k, *_ in pairs])
    observed = np.array([[x, y] for _, _, x, y, _ in pairs])

    def pixels_of(p):
        return project_world(world, position + p[:3], rodrigues(p[3:]) @ rotation)[0]

    def residual(p):
        prior = np.r_[p[:3] / prior_sigma[0], p[3:] / prior_sigma[1]]
        return np.r_[((pixels_of(p) - observed) / pixel_sigma).ravel(), prior]

    result = least_squares(residual, np.zeros(6), loss="soft_l1", f_scale=2., x_scale=np.r_[np.ones(3), np.full(3, .1)])
    p = result.x
    base = pixels_of(p).ravel()
    jacobian = np.empty((len(base), 6))
    for i in range(6):
        step = np.zeros(6)
        step[i] = 1e-4
        jacobian[:, i] = (pixels_of(p + step).ravel() - base) / 1e-4 / pixel_sigma
    information = jacobian.T @ jacobian + np.diag(np.r_[np.full(3, 1 / prior_sigma[0] ** 2), np.full(3, 1 / prior_sigma[1] ** 2)])
    covariance = np.linalg.inv(information)
    rms = float(np.sqrt(np.mean(np.sum((pixels_of(p) - observed) ** 2, axis=1))))
    return position + p[:3], rodrigues(p[3:]) @ rotation, covariance, rms
