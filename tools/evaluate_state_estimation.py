"""Run the RGB-only gate-corner detector, PnP and the Kalman filter over a recorded flight and score the estimate.

Input is the tick-level trace written with A2RL_ELODIN_TRACE (true state and noisy IMU). Frames are rendered from the true
state, the detector sees only those RGB frames, and the filter sees only the IMU and the detections.
"""
import argparse
import os
from pathlib import Path
import time

import numpy as np

os.environ.setdefault("A2RL_COURSE", "2026-practice")
import torch  # noqa: E402

from training import gate_detector as detector, gate_geometry as gg, gate_pose as pose  # noqa: E402
from training.sim import CameraRenderer, load_sim  # noqa: E402
from training.state_estimator import StateEstimator, log_map  # noqa: E402

CAMERA_HZ = 30


def attitude_error(R_estimate, R_true):
    return np.degrees(np.linalg.norm(log_map(R_estimate @ R_true.T)))


def perturbed_map(sigma, yaw_sigma, seed=1):
    """Gate corners the estimator believes in: each gate shifted (horizontally sigma, vertically sigma/2) and yawed."""
    rng = np.random.default_rng(seed)
    corners = gg.CORNER_WORLD.copy()
    for g in range(len(corners)):
        center = gg.GATES[g, :3]
        angle = np.radians(rng.normal(0., yaw_sigma))
        c, s = np.cos(angle), np.sin(angle)
        rotated = (corners[g] - center) @ np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
        corners[g] = center + rotated + rng.normal(0., 1., 3) * np.array([sigma, sigma, sigma / 2])
    return corners


def run(trace, model, threshold, fuse, start=0., exposure=1., breakup=0.):
    t, truth_p, truth_v, quat, gyro, accel = trace[:, 0], trace[:, 1:4], trace[:, 4:7], trace[:, 7:11], trace[:, 11:14], trace[:, 14:17]
    first = int(np.searchsorted(t, start))
    rotations = [gg.rotation(q) for q in quat]
    rng = np.random.default_rng(0)
    estimator = StateEstimator(truth_p[first] + rng.normal(0, .1, 3), truth_v[first], pose.rodrigues(rng.normal(0, np.radians(1.), 3)) @ rotations[first])
    renderer = CameraRenderer(load_sim(), 480, 360, exposure=exposure, breakup=breakup)
    next_frame, stats = t[first], dict(frames=0, detected=0, solved=0, accepted=0)
    errors = np.empty((len(t) - first, 3))
    for k in range(first, len(t)):
        if k > first:
            estimator.predict(gyro[k], accel[k], t[k] - t[k - 1])
        if fuse and t[k] >= next_frame:
            next_frame += 1 / CAMERA_HZ
            stats["frames"] += 1
            state = [*truth_p[k], *truth_v[k], *quat[k], 0., 0., 0.]
            peaks = detector.detect_corners(model, renderer.render_pose(state, t[k]), threshold)
            pairs = pose.associate(peaks, estimator.p, estimator.R)
            stats["detected"] += len(peaks) > 0
            solved = pose.solve_pose(pairs, estimator.p, estimator.R)
            if solved is not None:
                stats["solved"] += 1
                position, rotation, covariance, rms = solved
                if rms < 3.:
                    stats["accepted"] += estimator.update_pose(position, rotation, covariance)
        errors[k - first] = (np.linalg.norm(estimator.p - truth_p[k]), np.linalg.norm(estimator.v - truth_v[k]),
                             attitude_error(estimator.R, rotations[k]))
    return t[first:], errors, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--detector", type=Path, default=Path("assets/gate-detector.pt"))
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--start", type=float, default=1.5, help="seconds into the trace at which the estimate starts")
    parser.add_argument("--map-sigma", type=float, default=0., help="error of the believed gate positions in meters")
    parser.add_argument("--map-yaw", type=float, default=0., help="error of the believed gate headings in degrees")
    parser.add_argument("--exposure", type=float, default=1.)
    parser.add_argument("--breakup", type=float, default=0., help="HDZero-style video breakup strength")
    parser.add_argument("--fused-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    trace = np.load(args.trace)
    model = detector.load(args.detector)
    if args.map_sigma or args.map_yaw:
        gg.CORNER_WORLD = perturbed_map(args.map_sigma, args.map_yaw)
    for fuse in ((True,) if args.fused_only else (False, True)):
        began = time.time()
        t, errors, stats = run(trace, model, args.threshold, fuse, args.start, args.exposure, args.breakup)
        label = "camera + IMU" if fuse else "IMU only  "
        rms = np.sqrt(np.mean(errors ** 2, axis=0))
        print(f"{label}: position RMSE {rms[0]:.2f} m, velocity RMSE {rms[1]:.2f} m/s, attitude RMSE {rms[2]:.2f} deg, "
              f"final position error {errors[-1, 0]:.2f} m, max {errors[:, 0].max():.2f} m  ({time.time() - began:.0f} s)")
        if fuse:
            print(f"   camera frames {stats['frames']}, with detections {stats['detected']}, pose solved {stats['solved']}, "
                  f"accepted by the filter {stats['accepted']}")
            for second in range(int(t[0]) + 1, int(t[-1]), 5):
                m = (t >= second) & (t < second + 5)
                print(f"   t {second:2d}-{second + 5:2d} s: position error mean {errors[m, 0].mean():.2f} m, max {errors[m, 0].max():.2f} m")


if __name__ == "__main__":
    main()
