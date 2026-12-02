"""Write a randomized airframe profile for A2RL_AIRFRAME (domain randomization around the identified plant)."""
import argparse
from pathlib import Path
import tomllib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Uniform relative spread per key. Rotor limit sags with the battery: 3283-3470 rad/s in the logs against 3400.
SPREAD = {
    "motor_thrust_coefficient": .15, "linear_drag": .3, "quadratic_drag": .3, "angular_drag": .3,
    "torque_arm_scale": .2, "motor_yaw_torque_m": .3, "rotor_inertia_kg_m2": .3,
    "motor_time_constant_up_s": .3, "motor_time_constant_down_s": .3, "motor_time_constant_s": .3,
}
RANGES = {"motor_limit_rad_s": (3283 / 3400, 3470 / 3400)}


def dump(profile):
    return "".join(f"{key} = {value!r}\n" if not isinstance(value, str) else f'{key} = "{value}"\n'
                   for key, value in profile.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("output")
    parser.add_argument("--base", default=ROOT / "assets/a2rl-2025-airframe.toml")
    parser.add_argument("--scale", type=float, default=1., help="multiplier on every spread")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    with open(args.base, "rb") as file:
        profile = tomllib.load(file)
    for key, spread in SPREAD.items():
        if key in profile:
            profile[key] = np.asarray(profile[key]) * rng.uniform(1 - spread * args.scale, 1 + spread * args.scale)
            profile[key] = profile[key].tolist() if profile[key].ndim else float(profile[key])
    for key, (low, high) in RANGES.items():
        profile[key] *= rng.uniform(low, high)
    profile["name"] = f"{profile['name']} variant {args.seed}"
    Path(args.output).write_text(dump(profile))


if __name__ == "__main__":
    main()
