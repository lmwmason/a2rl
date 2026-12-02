"""Point-mass minimum-time lap through the 2026 gates: cubic Hermite segments, free gate speeds and lateral offsets.

Each gate is crossed along its normal. The thrust acceleration |a + g| is limited; the path is one lap, closed.
This is a lower bound on lap time for a given acceleration limit, not a flyable plan (no attitude, rate or camera limits).
"""
import argparse

import numpy as np
from scipy.optimize import minimize

GATES = np.array([
    [12.5, 2., 1.47, 180.], [6.5, 6., 1.47, 135.], [5.5, 14., 1.47, 120.], [2.5, 24., 1.47, 90.],
    [7.5, 30., 1.47, -10.], [12.2, 22., 1.47, 0.], [17.5, 30., 3.97, 80.], [17.5, 30., 1.47, -100.],
    [18.5, 22., 1.47, -80.], [20.5, 14., 1.47, -100.], [18.5, 6., 3.97, -135.], [18.5, 6., 1.47, -135.]])
G = 9.80665
N = len(GATES)
CENTER = GATES[:, :3]
NORMAL = np.column_stack([np.cos(np.radians(GATES[:, 3])), np.sin(np.radians(GATES[:, 3])), np.zeros(N)])
SIDE = np.column_stack([-NORMAL[:, 1], NORMAL[:, 0], np.zeros(N)])
S = np.linspace(0., 1., 25)


def segment(i, x):
    """Hermite coefficients and duration for the segment from gate i to the next, given decision vector x."""
    j = (i + 1) % N
    duration, speed, offset = x[:N], x[N:2 * N], x[2 * N:]
    p0, p1 = CENTER[i] + offset[i] * SIDE[i], CENTER[j] + offset[j] * SIDE[j]
    m0, m1 = speed[i] * NORMAL[i], speed[j] * NORMAL[j]
    return p0, p1, m0, m1, duration[i]


def sample(i, x, s):
    p0, p1, m0, m1, T = segment(i, x)
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    d00, d10, d01, d11 = 6 * s**2 - 6 * s, 3 * s**2 - 4 * s + 1, -6 * s**2 + 6 * s, 3 * s**2 - 2 * s
    a00, a10, a01, a11 = 12 * s - 6, 6 * s - 4, -12 * s + 6, 6 * s - 2
    col = lambda f: f[:, None]
    pos = col(h00) * p0 + col(h10) * T * m0 + col(h01) * p1 + col(h11) * T * m1
    vel = (col(d00) * p0 + col(d10) * T * m0 + col(d01) * p1 + col(d11) * T * m1) / T
    acc = (col(a00) * p0 + col(a10) * T * m0 + col(a01) * p1 + col(a11) * T * m1) / T**2
    return pos, vel, acc


def solve(a_thrust, v_max, offset_max, seed=0):
    rng = np.random.default_rng(seed)
    lengths = np.linalg.norm(CENTER - np.roll(CENTER, -1, axis=0), axis=1)
    x0 = np.r_[lengths / 8. + .3, np.full(N, 8.), np.zeros(N)]

    def thrust_margin(x):
        out = []
        for i in range(N):
            _, vel, acc = sample(i, x, S)
            out.append(a_thrust ** 2 - np.sum((acc + np.array([0., 0., G])) ** 2, axis=1))
            out.append(v_max ** 2 - np.sum(vel ** 2, axis=1))
        return np.concatenate(out)

    def height(x):
        return np.concatenate([sample(i, x, S)[0][:, 2] - .3 for i in range(N)] + [6. - sample(i, x, S)[0][:, 2] for i in range(N)])

    bounds = [(.15, 4.)] * N + [(1., v_max)] * N + [(-offset_max, offset_max)] * N
    result = minimize(lambda x: x[:N].sum(), x0, method="SLSQP", bounds=bounds,
                      constraints=[{"type": "ineq", "fun": thrust_margin}, {"type": "ineq", "fun": height}],
                      options={"maxiter": 400, "ftol": 1e-7})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thrust", type=float, nargs="+", default=[25., 35., 50.], help="thrust acceleration limits, m/s^2")
    parser.add_argument("--vmax", type=float, default=30.)
    parser.add_argument("--offset", type=float, default=.4, help="lateral offset allowed in each gate, m")
    args = parser.parse_args()
    length = 0.
    for a in args.thrust:
        r = solve(a, args.vmax, args.offset)
        x = r.x
        pts = np.vstack([sample(i, x, S)[0] for i in range(N)])
        length = np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))
        speeds = np.concatenate([np.linalg.norm(sample(i, x, S)[1], axis=1) for i in range(N)])
        print(f"thrust limit {a:4.0f} m/s2 ({a / G:.1f} g): lap {x[:N].sum():5.2f} s, path {length:5.1f} m, "
              f"mean {length / x[:N].sum():4.1f} m/s, peak {speeds.max():4.1f} m/s  ({'ok' if r.success else r.message})")


if __name__ == "__main__":
    main()
