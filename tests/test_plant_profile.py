import math
from pathlib import Path
import re
import tomllib
import unittest

import numpy as np

from tools import identify_rotor_moments as moments

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "runs/monorace"
with (ROOT / "assets/a2rl-2025-airframe.toml").open("rb") as file:
    PROFILE = tomllib.load(file)
FIT = (LOGS / "log8-imu", LOGS / "log8-ekf", 55., 69.8)
HELD_OUT = ((LOGS / "log5/imu.csv", LOGS / "log5-ekf", 10.85, 30.), (LOGS / "log7/imu.csv", LOGS / "log7-ekf", 26.45, 44.5))
HAVE_LOGS = all(Path(x[0]).exists() and Path(x[1]).exists() for x in (FIT, *HELD_OUT))
FRD_TO_FLU = np.array([1., -1., -1.])  # Logged forward/right/down body axes to the plant's forward/left/up.


class ProfileTest(unittest.TestCase):
    def test_rust_teacher_uses_the_profile_rotor_limit(self):
        limit = re.search(r"const RPM_RAD_MAX: f32 = ([\d.]+);", (ROOT / "src/lib.rs").read_text())[1]
        self.assertEqual(float(limit), PROFILE["motor_limit_rad_s"])

    @unittest.skipUnless(HAVE_LOGS, "MonoRace logs not present")
    def test_roll_pitch_model_matches_flight_logs(self):
        models = moments.fit(*moments.windows(*FIT))
        inertia = np.array(PROFILE["inertia_kg_m2"])
        implied = PROFILE["motor_thrust_coefficient"] * PROFILE["motor_arm_m"] * math.sin(math.pi / 4) \
            / inertia[:2] * np.array(PROFILE["torque_arm_scale"])
        for axis in range(2):
            c = models[axis]
            self.assertAlmostEqual(np.abs(c[:4]).mean() / implied[axis], 1., delta=.1)
            self.assertAlmostEqual(PROFILE["angular_drag"][axis] / inertia[axis] / -c[5], 1., delta=.1)
            sign = 1. if axis == 0 else -1.  # Pitch is positive nose up in the logs and nose down in the plant.
            for key, block in (("moment_velocity", c[6:9]), ("moment_velocity_speed", c[9:12])):
                np.testing.assert_allclose(PROFILE[key][axis], sign * block * FRD_TO_FLU, atol=.05)
        for log in HELD_OUT:
            held_out = moments.windows(*log)
            for axis in range(2):
                r2, slope, _ = moments.score(*held_out, models, axis)
                self.assertGreater(r2, .5)
                self.assertAlmostEqual(slope, 1., delta=.25)

    @unittest.skipUnless(HAVE_LOGS, "MonoRace logs not present")
    def test_yaw_terms_match_flight_logs_on_every_segment(self):
        for imu, ekf, start, stop in (FIT[:2] + (55., 62.4), FIT[:2] + (62.4, 69.8), *HELD_OUT):
            torque, inertia = moments.yaw_terms(*moments.windows(imu, ekf, start, stop), PROFILE["inertia_kg_m2"][2],
                                                PROFILE["motor_thrust_coefficient"])
            self.assertAlmostEqual(torque / PROFILE["motor_yaw_torque_m"], 1., delta=.5)
            self.assertAlmostEqual(inertia / PROFILE["rotor_inertia_kg_m2"], 1., delta=.35)


if __name__ == "__main__":
    unittest.main()
