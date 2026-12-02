"""Error-state Kalman filter: IMU propagation at kHz rates, gate-corner PnP pose updates at camera rate."""
import numpy as np

GRAVITY = np.array([0., 0., -9.80665])


def skew(v):
    return np.array([[0., -v[2], v[1]], [v[2], 0., -v[0]], [-v[1], v[0], 0.]])


def exp_map(w):
    angle = np.linalg.norm(w)
    if angle < 1e-9:
        return np.eye(3) + skew(w)
    K = skew(w / angle)
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def log_map(R):
    cos = np.clip((np.trace(R) - 1) / 2, -1., 1.)
    angle = np.arccos(cos)
    if angle < 1e-9:
        return np.zeros(3)
    return angle / (2 * np.sin(angle)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


class StateEstimator:
    """Nominal state (position, velocity, body-to-world rotation, accelerometer and gyro bias) and its 15x15 covariance.

    The error state is [position, velocity, world-frame rotation, accel bias, gyro bias] with R_true = exp(error) R.
    """

    def __init__(self, position, velocity, rotation, accel_noise=.1, gyro_noise=.1, bias_walk=1e-3,
                 initial_sigma=(.1, .1, .02, .05, .02)):
        self.p, self.v, self.R = np.array(position, float), np.array(velocity, float), np.array(rotation, float)
        self.ba, self.bg = np.zeros(3), np.zeros(3)
        self.P = np.diag(np.repeat(np.square(initial_sigma), 3))
        self.accel_noise, self.gyro_noise, self.bias_walk = accel_noise, gyro_noise, bias_walk

    def predict(self, gyro, accel, dt):
        omega, f = gyro - self.bg, accel - self.ba
        a = self.R @ f + GRAVITY
        F = np.zeros((15, 15))
        F[0:3, 3:6] = np.eye(3)
        F[3:6, 6:9] = -skew(self.R @ f)
        F[3:6, 9:12] = -self.R
        F[6:9, 12:15] = -self.R
        phi = np.eye(15) + F * dt
        Q = np.zeros((15, 15))
        Q[3:6, 3:6] = np.eye(3) * self.accel_noise ** 2 * dt
        Q[6:9, 6:9] = np.eye(3) * self.gyro_noise ** 2 * dt
        Q[9:15, 9:15] = np.eye(6) * self.bias_walk ** 2 * dt
        self.P = phi @ self.P @ phi.T + Q
        self.p = self.p + self.v * dt + .5 * a * dt * dt
        self.v = self.v + a * dt
        self.R = self.R @ exp_map(omega * dt)

    def update_pose(self, position, rotation, covariance, gate=25.):
        """Fuse a camera pose (position, body-to-world rotation) with a 6x6 covariance. Returns True when accepted."""
        r = np.r_[position - self.p, log_map(rotation @ self.R.T)]
        H = np.zeros((6, 15))
        H[0:3, 0:3] = np.eye(3)
        H[3:6, 6:9] = np.eye(3)
        S = H @ self.P @ H.T + covariance
        if r @ np.linalg.solve(S, r) > gate:
            return False
        K = self.P @ H.T @ np.linalg.inv(S)
        delta = K @ r
        self.p, self.v = self.p + delta[0:3], self.v + delta[3:6]
        self.R = exp_map(delta[6:9]) @ self.R
        self.ba, self.bg = self.ba + delta[9:12], self.bg + delta[12:15]
        I_KH = np.eye(15) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ covariance @ K.T
        return True
