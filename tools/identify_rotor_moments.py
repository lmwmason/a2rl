"""Fit rotor speed, body velocity -> body angular-rate change on MonoRace logs and test it on held-out flights.

Over each 50 ms window the gyro change is regressed on the integrated squared rotor speeds, the gyro cross term, rate
damping, body velocity and body velocity times rotor speed (roll, pitch), or on rotor speeds and their change (yaw).
Logged body axes are forward/right/down and the rotor order is Betaflight's (1 RR, 2 FR, 3 RL, 4 FL). Body velocity
comes from the EKF log, rotated by its attitude.
"""
import argparse

import numpy as np
from scipy.signal import butter, sosfiltfilt

WINDOW = 0.05
ROTOR_LIMIT = 3400.


def body_velocity(ekf, t):
    """EKF world velocity rotated into the logged forward/right/down body frame."""
    v = np.column_stack([np.interp(t, ekf[:, 0], ekf[:, k]) for k in (5, 6, 7)])
    r, p, y = (np.interp(t, ekf[:, 0], np.unwrap(ekf[:, k])) for k in (8, 9, 10))
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.column_stack([
        v[:, 0] * cy * cp + v[:, 1] * sy * cp - v[:, 2] * sp,
        v[:, 0] * (cy * sp * sr - sy * cr) + v[:, 1] * (sy * sp * sr + cy * cr) + v[:, 2] * cp * sr,
        v[:, 0] * (cy * sp * cr + sy * sr) + v[:, 1] * (sy * sp * cr - cy * sr) + v[:, 2] * cp * cr])


def windows(imu_path, ekf_path, start, stop, cutoff=40.):
    data = np.loadtxt(imu_path, delimiter=",", skiprows=1, usecols=range(13))
    ekf = np.loadtxt(ekf_path, delimiter=",", skiprows=1, usecols=range(11))
    ekf = ekf[np.argsort(ekf[:, 0])]
    t = data[(keep := (data[:, 0] >= start) & (data[:, 0] < stop)), 0]
    gyro, rotor = data[keep, 2:5], data[keep, 8:12]
    dt = np.median(np.diff(t))
    sos = butter(4, cutoff, fs=1 / dt, output="sos")
    gyro, rotor = sosfiltfilt(sos, gyro, axis=0), sosfiltfilt(sos, rotor, axis=0)
    velocity, speed_fraction = body_velocity(ekf, t), rotor.mean(1) / ROTOR_LIMIT
    step = round(WINDOW / dt)
    rows, change = [], []
    for i in range(200, len(t) - step - 200, step // 2):  # Skip the filter edge transients.
        speed = rotor[i:i + step]
        if not np.all((speed > 500) & (speed < 4500)):
            continue
        g, v, s = gyro[i:i + step].mean(axis=0), velocity[i:i + step].mean(axis=0) * WINDOW, speed_fraction[i:i + step].mean()
        rows.append(np.r_[(speed ** 2).mean(0) * WINDOW, speed.mean(0) * WINDOW, rotor[i + step] - rotor[i],
                          g[1] * g[2] * WINDOW, g[0] * g[2] * WINDOW, g[0] * g[1] * WINDOW, WINDOW, g * WINDOW, v, v * s])
        change.append(gyro[i + step] - gyro[i])
    return np.array(rows), np.array(change)


def design(rows, axis):
    squared, linear, delta, cross, one, rate, v, vs = (rows[:, :4], rows[:, 4:8], rows[:, 8:12], rows[:, 12:15], rows[:, 15:16],
                                                       rows[:, 16:19], rows[:, 19:22], rows[:, 22:25])
    if axis < 2:
        return np.c_[squared, cross[:, axis], rate[:, axis], v, vs]
    return np.c_[linear, delta, cross[:, 2], rate[:, 2], one]


def fit(rows, change):
    return [np.linalg.lstsq(design(rows, axis), change[:, axis], rcond=None)[0] for axis in range(3)]


SPIN = np.array([1., -1., -1., 1.])  # Diagonal rotors share a direction.


def yaw_terms(rows, change, inertia_z, thrust_coefficient):
    """Constrained yaw fit: rotor drag torque per thrust (m) and rotor inertia (kg m^2) from the reaction to acceleration."""
    x = np.c_[rows[:, :4] @ SPIN, rows[:, 8:12] @ SPIN, rows[:, 14], rows[:, 18], rows[:, 15]]
    drag, reaction = np.linalg.lstsq(x, change[:, 2], rcond=None)[0][:2]
    return abs(drag) * inertia_z / thrust_coefficient, abs(reaction) * inertia_z


def score(rows, change, models, axis):
    x, y = design(rows, axis) @ models[axis], change[:, axis]
    error = y - x
    return 1 - error @ error / ((y - y.mean()) @ (y - y.mean())), x @ y / (x @ x), np.sqrt(np.mean(error ** 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", nargs=4, required=True, metavar=("IMU", "EKF", "START", "STOP"))
    parser.add_argument("--flight", action="append", nargs=5, default=[], metavar=("NAME", "IMU", "EKF", "START", "STOP"))
    args = parser.parse_args()
    data = windows(args.fit[0], args.fit[1], float(args.fit[2]), float(args.fit[3]))
    models = fit(*data)
    for axis, name in enumerate(("roll", "pitch")):
        c = models[axis]
        print(f"{name}: rotor coefficients {np.array2string(c[:4], precision=3)}, damping {c[5]:.2f}/s, "
              f"body velocity {np.array2string(c[6:9], precision=2)}, velocity x speed {np.array2string(c[9:12], precision=2)}")
    yaw_torque, rotor_inertia = yaw_terms(*data, inertia_z=0.0062, thrust_coefficient=1.436723e-6)
    print(f"yaw torque per thrust {yaw_torque:.4f} m, rotor inertia {rotor_inertia:.2e} kg m^2 (Iz 0.0062)")
    for name, imu, ekf, start, stop in args.flight:
        held_out = windows(imu, ekf, float(start), float(stop))
        for axis, axis_name in enumerate(("roll", "pitch", "yaw")):
            r2, slope, rmse = score(*held_out, models, axis)
            print(f"{name} {axis_name:5s} held-out R2 {r2:.3f}  slope {slope:.2f}  RMSE {rmse:.2f} rad/s per 50 ms")


if __name__ == "__main__":
    main()
