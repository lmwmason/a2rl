"""Identify the quadrotor plant from logged motor outputs by matching open-loop rollouts to flight logs.

Input is the TII Racing 500 Hz CSV columns saved by tools/fetch_tii_logs.py. The model sees only the logged motor
outputs and battery voltage, plus the logged attitude for the translational part. It predicts body rates and world
velocity over a 0.3 s horizon, which is compared with the gyro and the mocap velocity. A linear regression on the
filtered signals supplies the starting point for the rollout fit.
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.optimize import minimize
from scipy.signal import butter, sosfiltfilt

jax.config.update("jax_enable_x64", True)
DT, WARM, HORIZON, V0, G = 0.002, 50, 150, 22.2, 9.81
SOS = butter(4, 40, fs=1 / DT, output="sos")


def load(path, cutoff=60.):
    columns = (Path(path).parent / "columns.txt").read_text().split("\n")
    d = np.load(path)
    col = {name: i for i, name in enumerate(columns)}
    sos = butter(4, cutoff, fs=1 / DT, output="sos")
    return {
        "u": d[:, [col[f"thrust[{i}]"] for i in range(4)]],
        "volt": d[:, col["vbat"]],
        "gyro": sosfiltfilt(sos, d[:, [col[f"gyro_{a}"] for a in "xyz"]], axis=0),
        "vel": d[:, [col[f"drone_velocity_linear_{a}"] for a in "xyz"]],
        "to_world": np.transpose(d[:, col["drone_rot[0]"]:col["drone_rot[8]"] + 1].reshape(-1, 3, 3), (0, 2, 1)),
        "height": d[:, col["drone_z"]],
    }


def windows(flight, stride=75):
    length = WARM + HORIZON
    starts = [i for i in range(0, len(flight["u"]) - length, stride)
              if flight["height"][i:i + length].min() > .3 and flight["u"][i:i + length].mean() > .12]
    index = np.array(starts)[:, None] + np.arange(length)
    first = np.array(starts) + WARM
    return {
        "u": flight["u"][index], "volt": flight["volt"][index], "to_world": flight["to_world"][index],
        "gyro0": flight["gyro"][first], "vel0": flight["vel"][first],
        "gyro": flight["gyro"][index[:, WARM:]], "vel": flight["vel"][index[:, WARM:]],
        "speed": np.linalg.norm(flight["vel"][index[:, WARM:]], axis=-1).mean(1),
    }


def concat(parts):
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def lagged(u, volt, tau_up, tau_down, nonlinearity=.5, exponent=1.):
    """Rotor speed fraction, with the same lag and drive law as the rollout model."""
    drive = np.clip((1 - nonlinearity) * u + nonlinearity * u ** 2, 1e-6, None)
    target = np.sqrt(drive) * (volt[:, None] / V0) ** exponent
    s = np.empty_like(target)
    s[0] = target[0]
    for k in range(1, len(s)):
        alpha = 1. - np.exp(-DT / np.where(target[k] > s[k - 1], tau_up, tau_down))
        s[k] = s[k - 1] + alpha * (target[k] - s[k - 1])
    return s


def regression_start(flights, tau_up=.01, tau_down=.015):
    """Closed-form starting point: angular acceleration on lagged rotor terms and speed-dependent moments."""
    rows = [[], [], []]
    targets = [[], [], []]
    for f in flights:
        s = lagged(f["u"], f["volt"], tau_up, tau_down)
        q, sd = sosfiltfilt(SOS, s ** 2, axis=0), np.gradient(sosfiltfilt(SOS, s, axis=0), DT, axis=0)
        mean_s = s.mean(1, keepdims=True)
        gyro = sosfiltfilt(SOS, f["gyro"], axis=0)
        accel = np.gradient(gyro, DT, axis=0)
        body_v = np.einsum("nji,nj->ni", f["to_world"], f["vel"])
        for ax in range(3):
            rows[ax].append(np.hstack([q, sd, (gyro[:, (ax + 1) % 3] * gyro[:, (ax + 2) % 3])[:, None], gyro[:, ax:ax + 1],
                                       np.ones((len(q), 1)), body_v, body_v * mean_s, gyro * mean_s]))
            targets[ax].append(accel[:, ax])
    return [np.linalg.lstsq(np.vstack(rows[ax]), np.concatenate(targets[ax]), rcond=None)[0] for ax in range(3)]


def initial(flights):
    c = regression_start(flights)
    return {
        "log_tau": jnp.log(jnp.array([.01, .015])), "nonlinearity": jnp.array(.5), "voltage_exponent": jnp.array(1.),
        "thrust": jnp.array(58.), "inflow": jnp.array([3.1, 2.2]),
        "drag": jnp.array([.3, 0., .3, 0., 0., 0.]),
        "torque": jnp.array([x[0:4] for x in c]), "reaction": jnp.array([x[4:8] for x in c]),
        "cross": jnp.array([x[8] for x in c]), "damping": jnp.array([-x[9] for x in c]),
        "bias": jnp.array([x[10] for x in c]),
        "moment_v": jnp.array([x[11:14] for x in c]), "moment_vs": jnp.array([x[14:17] for x in c]),
        "moment_gs": jnp.array([x[17:20] for x in c]),
    }


def rollout(p, w):
    tau = jnp.exp(p["log_tau"])
    drive = jnp.clip((1 - p["nonlinearity"]) * w["u"] + p["nonlinearity"] * w["u"] ** 2, 1e-6, None)
    target = jnp.sqrt(drive) * (jnp.clip(w["volt"][..., None], 10., 30.) / V0) ** p["voltage_exponent"]

    def lag(s, target_k):
        alpha = 1. - jnp.exp(-DT / jnp.where(target_k > s, tau[0], tau[1]))
        return s + alpha * (target_k - s)

    def step(carry, x):
        s, gyro, vel = carry
        target_k, to_world = x
        s_next = lag(s, target_k)
        rate = (s_next - s) / DT
        q, mean_s = s_next ** 2, s_next.mean(-1)
        body_v = jnp.einsum("bji,bj->bi", to_world, vel)
        tip = 146. * mean_s + 1.
        inflow = 1. + p["inflow"][0] * jnp.arctan(-body_v[:, 2] / tip) \
            + p["inflow"][1] * (body_v[:, 0] ** 2 + body_v[:, 1] ** 2) / tip ** 2
        d = p["drag"]
        force = jnp.stack([
            -(d[0] * (1 + d[5] * mean_s) + d[1] * jnp.abs(body_v[:, 0])) * body_v[:, 0],
            -(d[2] * (1 + d[5] * mean_s) + d[3] * jnp.abs(body_v[:, 1])) * body_v[:, 1],
            p["thrust"] * mean_s ** 2 * inflow - d[4] * jnp.abs(body_v[:, 2]) * body_v[:, 2]], -1)
        accel = jnp.einsum("bij,bj->bi", to_world, force) + jnp.array([0., 0., -G])
        cross = jnp.stack([gyro[:, 1] * gyro[:, 2], gyro[:, 2] * gyro[:, 0], gyro[:, 0] * gyro[:, 1]], -1)
        alpha_body = (q @ p["torque"].T + rate @ p["reaction"].T + p["cross"] * cross - p["damping"] * gyro + p["bias"]
                      + body_v @ p["moment_v"].T + (body_v * mean_s[:, None]) @ p["moment_vs"].T
                      + (gyro * mean_s[:, None]) @ p["moment_gs"].T)
        gyro_next, vel_next = gyro + DT * alpha_body, vel + DT * accel
        return (s_next, gyro_next, vel_next), (gyro_next, vel_next)

    xs = (jnp.swapaxes(target, 0, 1), jnp.swapaxes(w["to_world"], 0, 1))
    s_warm, _ = jax.lax.scan(lambda s, x: (lag(s, x[0]), None), target[:, 0], (xs[0][:WARM], xs[1][:WARM]))
    _, (gyro_seq, vel_seq) = jax.lax.scan(step, (s_warm, w["gyro0"], w["vel0"]), (xs[0][WARM:], xs[1][WARM:]))
    return jnp.swapaxes(gyro_seq, 0, 1), jnp.swapaxes(vel_seq, 0, 1)


def loss(p, w, gyro_scale=1., vel_scale=.5):
    gyro, vel = rollout(p, w)
    error = jnp.mean(((gyro - w["gyro"]) / gyro_scale) ** 2) + jnp.mean(((vel - w["vel"]) / vel_scale) ** 2)
    return jnp.where(jnp.isfinite(error), error, 1e6)


SPEED_BINS = (0., 5., 10., 15., 100.)


def by_speed(p, w):
    """RMSE per mean-speed bin: velocity (norm of error) and body-rate error (norm)."""
    gyro, vel = rollout(p, {k: jnp.asarray(v) for k, v in w.items() if k != "speed"})
    vel_err = np.sqrt(np.mean(np.sum((np.asarray(vel) - w["vel"]) ** 2, -1), 1))
    gyro_err = np.sqrt(np.mean(np.sum((np.asarray(gyro) - w["gyro"]) ** 2, -1), 1))
    hold_vel = np.sqrt(np.mean(np.sum((w["vel0"][:, None] - w["vel"]) ** 2, -1), 1))
    hold_gyro = np.sqrt(np.mean(np.sum((w["gyro0"][:, None] - w["gyro"]) ** 2, -1), 1))
    rows = []
    for low, high in zip(SPEED_BINS[:-1], SPEED_BINS[1:]):
        m = (w["speed"] >= low) & (w["speed"] < high)
        if m.any():
            rows.append((f"{low:.0f}-{high:.0f} m/s", int(m.sum()), vel_err[m].mean(), hold_vel[m].mean(),
                         gyro_err[m].mean(), hold_gyro[m].mean()))
    return rows


def evaluate(p, w):
    w = {k: v for k, v in w.items() if k != "speed"}
    gyro, vel = rollout(p, w)
    rmse = lambda a, b: np.sqrt(np.mean((np.asarray(a) - b) ** 2, axis=(0, 1)))
    hold = lambda x: np.repeat(x[:, None], HORIZON, 1)
    return {"gyro": rmse(gyro, w["gyro"]), "vel": rmse(vel, w["vel"]),
            "hold_gyro": rmse(hold(w["gyro0"]), w["gyro"]), "hold_vel": rmse(hold(w["vel0"]), w["vel"])}


def fit(train, start, iterations=300):
    flat, unravel = ravel_pytree(start)
    batch = {k: jnp.asarray(v) for k, v in train.items()}
    value_and_grad = jax.jit(jax.value_and_grad(lambda x: loss(unravel(x), batch)))
    print("start loss %.4f" % float(value_and_grad(flat)[0]), flush=True)

    def objective(x):
        value, grad = value_and_grad(jnp.asarray(x))
        grad = np.nan_to_num(np.asarray(grad))
        return float(value), grad

    result = minimize(objective, np.asarray(flat), jac=True, method="L-BFGS-B", options={"maxiter": iterations})
    print(f"loss {result.fun:.4f} after {result.nit} iterations ({result.message})", flush=True)
    return unravel(jnp.asarray(result.x))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--test", nargs="+", required=True)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--max-windows", type=int, default=2500)
    parser.add_argument("--min-speed", type=float, default=0., help="train only on windows faster than this (m/s)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    flights = [load(args.data / f"{name}.npy") for name in args.train]
    train = concat([windows(f) for f in flights])
    fast = train["speed"] >= args.min_speed
    train = {k: v[fast] for k, v in train.items()}
    keep = rng.permutation(len(train["u"]))[:args.max_windows]
    train = {k: v[keep] for k, v in train.items()}
    train = {k: v for k, v in train.items() if k != "speed"}
    print("training windows", len(train["u"]), flush=True)
    start = initial(flights)
    held = [windows(load(args.data / f"{name}.npy"), stride=150) for name in args.test]
    merged = concat(held)
    params = fit(train, start, args.iterations)
    print("held-out flights", args.test)
    print("speed bin      windows  vel RMSE  (hold)   rate RMSE  (hold)   [norms over 0.3 s]")
    for label, count, ve, hv, ge, hg in by_speed(params, merged):
        print(f"{label:12s} {count:8d} {ve:9.2f} ({hv:5.2f}) {ge:10.2f} ({hg:5.2f})", flush=True)
    if args.out:
        args.out.write_text(json.dumps({k: np.asarray(v).tolist() for k, v in params.items()}, indent=1))


if __name__ == "__main__":
    main()
