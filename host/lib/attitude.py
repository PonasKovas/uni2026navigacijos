"""Orientation filter: error-state Kalman filter (ESKF) over gyro, accelerometer and magnetometer.

State: orientation q (body -> world, world Z up) and the gyro bias b. The filter tracks only the
small error around them, 6 numbers: a rotation error dtheta (in world axes: R_true = Exp(dtheta) R)
and a bias error, with their covariance P.

- predict (every gyro sample): rotate by (gyro - b) * dt. Uncertainty grows.
- accel update: the accelerometer at rest measures "up" in body axes. Corrects pitch and roll
  (and through P the gyro bias), never yaw (masked, even where P links them). Skipped while the device swings (|a| off 1 g,
  fast rotation); what still doesn't fit is thrown out by a chi-square test on the innovation.
- mag update: only the heading of the field's horizontal part, after tilting it level with the
  current pitch/roll, so the magnetometer's errors can't reach pitch/roll. Corrects yaw (and the
  z gyro bias). Reference heading = the heading seen when it was set, so yaw 0 stays wherever
  the device pointed at the start.
"""

import numpy as np

from lib.rotations import level_orientation, matrix_to_quat, quat_exp, quat_mul, quat_normalize, quat_to_matrix, skew

DEG = np.pi / 180

# noise model (tuning: first guesses for an MPU-6050 and a QMC5883P indoors)
GYRO_NOISE = 0.01 * DEG        # rad/s/sqrt(Hz)
GYRO_BIAS_WALK = 0.002 * DEG   # rad/s/sqrt(s)
ACCEL_NOISE = 0.02             # unit-vector error of a reading
MAG_HEADING_NOISE = 5.0 * DEG  # rad. Its errors are slow (temperature, tilt, mounting), not white:
                               # trusted less, it steers yaw over seconds, not every sample
STILL_RATE_NOISE = 0.02 * DEG  # rad/s: a still window's mean gyro as a bias measurement

ACCEL_MAX_NORM_ERROR = 0.08    # g: further off 1 g and the reading isn't mostly gravity
ACCEL_MAX_RATE = 40 * DEG      # rad/s: rotating faster than this (off the axis: centripetal)
MAG_MIN_HORIZONTAL_UT = 5.0    # heading of a nearly vertical field is meaningless
MAG_MAX_NORM_ERROR = 0.2       # fraction off the expected field strength

CHI2_GATE = {1: 10.83, 3: 16.27}  # 99.9 %

E_Z = np.array([0.0, 0.0, 1.0])
# error states: rotation about world x, y, z (z = yaw), gyro bias x, y, z
ALL = np.ones(6)
NOT_YAW = np.array([1, 1, 0, 1, 1, 1.0])  # the accelerometer knows nothing about yaw
BIAS_ONLY = np.array([0, 0, 0, 1, 1, 1.0]) # a still moment: the bias, not the orientation


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Attitude:
    def __init__(self, up_body, gyro_bias, tilt_sigma=2 * DEG, bias_sigma=0.05 * DEG):
        """Start level-aware: world Z along `up_body` (a still accel reading), yaw 0."""
        self.q = matrix_to_quat(level_orientation(up_body))
        self.bias = np.array(gyro_bias, dtype=float)
        # yaw starts known exactly (it is defined as 0 here), tilt and bias are not
        self.P = np.diag([tilt_sigma**2, tilt_sigma**2, 1e-8, *[bias_sigma**2] * 3])
        self.mag_ref = None  # reference heading of the horizontal field, rad

    @property
    def R(self):
        return quat_to_matrix(self.q)

    def predict(self, dt, gyro):
        R = self.R
        self.q = quat_normalize(quat_mul(self.q, quat_exp((gyro - self.bias) * dt)))
        F = np.eye(6)
        F[0:3, 3:6] = -R * dt
        Q = np.diag([GYRO_NOISE**2 * dt] * 3 + [GYRO_BIAS_WALK**2 * dt] * 3)
        self.P = F @ self.P @ F.T + Q

    def _update(self, H, r, noise_var, gate=True, touches=ALL):
        """touches: which of the 6 error states this update may change (the rest stay, even if
        the covariance links them; Joseph form keeps P right for such a gain)."""
        S = H @ self.P @ H.T + noise_var * np.eye(len(r))
        S_inv = np.linalg.inv(S)
        if gate and float(r @ S_inv @ r) > CHI2_GATE[len(r)]:
            return  # doesn't fit what the filter knows: a bump, a magnet
        K = (self.P @ H.T @ S_inv) * touches[:, None]
        dx = K @ r
        self.q = quat_normalize(quat_mul(quat_exp(dx[0:3]), self.q))
        self.bias += dx[3:6]
        I_KH = np.eye(6) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + noise_var * K @ K.T  # Joseph form: stays symmetric

    def update_accel(self, accel, gyro):
        """accel in g (calibrated), gyro in rad/s (raw, only to judge the motion)."""
        norm = np.linalg.norm(accel)
        if abs(norm - 1.0) > ACCEL_MAX_NORM_ERROR or np.linalg.norm(gyro - self.bias) > ACCEL_MAX_RATE:
            return  # not mostly gravity right now
        R = self.R
        r = accel / norm - R.T @ E_Z
        H = np.zeros((3, 6))
        H[:, 0:3] = R.T @ skew(E_Z)
        self._update(H, r, ACCEL_NOISE**2, touches=NOT_YAW)

    def _heading(self, mag_body):
        m = self.R @ mag_body
        horizontal = np.hypot(m[0], m[1])
        return np.arctan2(m[1], m[0]), horizontal

    def set_mag_reference(self, mag_body):
        """Take the field's current heading as the reference: from now on the magnetometer holds
        yaw where it is (no jump). Not while the field is too steep to give a heading."""
        heading, horizontal = self._heading(mag_body)
        if horizontal >= MAG_MIN_HORIZONTAL_UT:
            self.mag_ref = heading

    def update_mag(self, mag_body, expected_ut):
        """mag_body in µT, hard-iron corrected AND rotated into the device's axes."""
        if self.mag_ref is None or abs(np.linalg.norm(mag_body) / expected_ut - 1.0) > MAG_MAX_NORM_ERROR:
            return  # no reference yet, or the field is bent (a magnet, steel nearby)
        heading, horizontal = self._heading(mag_body)
        if horizontal < MAG_MIN_HORIZONTAL_UT:
            return
        H = np.zeros((1, 6))
        H[0, 2] = 1.0
        r = np.array([_wrap(self.mag_ref - heading)])
        self._update(H, r, MAG_HEADING_NOISE**2)

    def update_still(self, gyro_mean):
        """The device is still: the mean gyro over the window is the bias (zero-rate update)."""
        H = np.zeros((3, 6))
        H[:, 3:6] = np.eye(3)
        self._update(H, gyro_mean - self.bias, STILL_RATE_NOISE**2, gate=False, touches=BIAS_ONLY)
