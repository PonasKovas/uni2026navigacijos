"""Rotation from the magnetometer's axes into the device's (see stream), found from motion at
every start: the magnetometer sits on its own board, at some angle to the IMU (maybe even with
its axes mirrored), and the setup changes between runs.

Model: the orientation filter (gyro + accelerometer, the magnetometer not used yet) gives R_k,
device -> world, at every magnetometer sample m_k. The earth's field is one constant vector b in
the world:
    R_k @ A @ (m_k - c) = b
A = the rotation wanted, c = what is left of the hard-iron offset after the MCU's calibration
(a µT or two off already costs degrees). Fit: alternate (b, c) = linear least squares and
A = best rotation (Procrustes, SVD). Coarse search first from all 48 axis-aligned orientations
(24 rotations, 24 mirrored) without c, then the best one refined with c.
The model can't tell A from -A (and b from -b): physics does, the field points down here (+70 deg
inclination), so b must point against world up.

Needs turning about two axes (pan and tilt): turned about one axis only, A can't be told from A
turned about that same axis. Progress measures exactly that (how far every device axis has
moved); target() plans where to turn next for the fastest progress.
"""

import collections
import itertools

import numpy as np

WINDOW_S = 40.0            # fit over this much data
FIT_POINTS = 400           # fit on at most this many samples (evenly picked)
MIN_SAMPLES = 150          # 3 s of magnetometer data
AXIS_SPREAD_NEEDED = 0.03  # spread (variance, rad^2) every device axis needs: ~10 deg rms
MAX_RMS_DEG = 6.0          # a fit must explain the data this well
OFFSET_RIDGE = 0.001       # keeps c near 0 only where the motion says nothing about it
HINT_PITCH = np.radians(35)      # targets within +- this pitch: further is awkward with a tripod
HINT_PAN_PITCH = np.radians(20)  # pans over HINT_PAN_TILTED only to targets this close to level
HINT_PAN_TILTED = np.radians(30)
HINT_MIN_MOVE = np.radians(15)   # no target closer than this
HINT_SPEED = np.radians(30)      # assumed turning speed, rad/s
HINT_REACHED = np.radians(6)     # this close to the target: plan the next one
HINT_TIMEOUT_S = 8.0             # not reached by then: plan again from where it is
MAG_RATE_HZ = 50
E_Z = np.array([0.0, 0.0, 1.0])

AXIS_ORIENTATIONS = [
    np.diag(signs) @ np.eye(3)[list(perm)]
    for perm in itertools.permutations(range(3))
    for signs in itertools.product((1, -1), repeat=3)
]


def _procrustes(a, c, det_sign):
    """Rotation (det_sign=1) or mirrored rotation (-1) A minimizing sum |A a_k - c_k|^2."""
    u, _, vt = np.linalg.svd(c.T @ a)
    d = det_sign * np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1.0, 1.0, d]) @ vt


def _field_and_offset(rs, ms, A, with_offset):
    """Best b (world) and c (magnetometer axes) for a given A."""
    y = np.einsum("kij,jl,kl->ki", rs, A, ms)  # R_k A m_k = b + R_k d,  d = A c
    if not with_offset:
        return y.mean(axis=0), np.zeros(3)
    n = len(ms)
    M = np.zeros((6, 6))
    M[0:3, 0:3] = n * np.eye(3)
    M[0:3, 3:6] = rs.sum(axis=0)
    M[3:6, 0:3] = M[0:3, 3:6].T
    M[3:6, 3:6] = n * (1 + OFFSET_RIDGE) * np.eye(3)  # sum R_k^T R_k = n I, plus the ridge
    v = np.concatenate([y.sum(axis=0), np.einsum("kji,kj->i", rs, y)])
    x = np.linalg.solve(M, v)
    return x[0:3], A.T @ x[3:6]


def residual_deg(rs, ms, A, c, b):
    """RMS angle between R_k A (m_k - c) and b."""
    v = np.einsum("kij,jl,kl->ki", rs, A, ms - c)
    cos = (v @ b) / (np.linalg.norm(v, axis=1) * np.linalg.norm(b))
    return float(np.degrees(np.sqrt(np.mean(np.arccos(np.clip(cos, -1, 1)) ** 2))))


def _refine(rs, ms, A, iterations, with_offset):
    det_sign = np.sign(np.linalg.det(A))
    for _ in range(iterations):
        b, c = _field_and_offset(rs, ms, A, with_offset)
        A = _procrustes(ms - c, np.einsum("kji,j->ki", rs, b), det_sign)
    b, c = _field_and_offset(rs, ms, A, with_offset)
    return A, c, b, residual_deg(rs, ms, A, c, b)


def fit(rs, ms):
    """rs: (N, 3, 3) device -> world rotations, ms: (N, 3) fields. Returns (A, c, rms_deg)."""
    coarse = min((_refine(rs, ms, a0, 6, False) for a0 in AXIS_ORIENTATIONS), key=lambda r: r[3])
    A, c, b, rms = _refine(rs, ms, coarse[0], 30, True)
    if b @ E_Z > 0:
        A = -A
    return A, c, rms


class Collector:
    """Gathers (orientation, field) pairs while the device moves; fits when there is enough."""

    def __init__(self):
        self.samples = collections.deque()  # (t, R, m)
        self.last_rms = None                # of the last attempt, to show why it didn't take
        self.goal = None                    # (yaw, pitch, time planned) of the current target

    def mag(self, t, field, R):
        """field: hard-iron corrected, magnetometer axes. R: device -> world from the filter."""
        self.samples.append((t, R, field))
        while t - self.samples[0][0] > WINDOW_S:
            self.samples.popleft()

    def _arrays(self):
        pick = np.linspace(0, len(self.samples) - 1, min(len(self.samples), FIT_POINTS)).astype(int)
        return (np.array([self.samples[i][1] for i in pick]),
                np.array([self.samples[i][2] for i in pick]))

    def _rotations(self):
        """(spreads of the least- and second-least moved device axes, mean rotation matrix).
        The spreads are the eigenvalues of mean (R_k - Rm)^T (R_k - Rm), which for rotations are
        1 - (singular values of Rm)^2: only the mean matters."""
        mean = self._arrays()[0].mean(axis=0)
        sv = np.linalg.svd(mean, compute_uv=False)
        return 1.0 - sv[0] ** 2, 1.0 - sv[1] ** 2, mean

    @staticmethod
    def _motion(least, second):
        """0..1 for the motion: a turn about one axis moves two device axes (up to 0.5), a
        second turn about another axis the third (the rest). Arrays work too."""
        need = AXIS_SPREAD_NEEDED
        return (np.minimum(second, need) + np.minimum(least, need)) / (2 * need)

    @property
    def progress(self):
        """0..1: how far the collected motion is from enough. 1 = every device axis moved
        AXIS_SPREAD_NEEDED (and MIN_SAMPLES)."""
        if len(self.samples) < 10:
            return 0.0
        least, second, _ = self._rotations()
        return float(self._motion(least, second) * min(len(self.samples) / MIN_SAMPLES, 1.0))

    def target(self, R_now):
        """Where to turn next, as (yaw, pitch) in degrees, None when the motion is enough.

        Plans instead of reacting: since only the mean orientation matters (see _rotations), the
        progress after any move is cheap to predict. Every reachable target (pan up to 120 deg,
        tilt within +-HINT_PITCH, big pans only near level; a tripod head moves both at once,
        so diagonals too) is scored by the progress gained along the straight path to it per
        second of turning, and the best one is kept until it is reached (or HINT_TIMEOUT_S
        passes), so the hint doesn't change its mind on the way."""
        if len(self.samples) < 10:
            return None
        t = self.samples[-1][0]
        least, second, mean = self._rotations()
        if least >= AXIS_SPREAD_NEEDED:
            self.goal = None
            return None
        yaw = np.arctan2(R_now[1, 0], R_now[0, 0])
        pitch = np.arcsin(np.clip(R_now[2, 0], -1, 1))
        if self.goal is not None:
            gy, gp, since = self.goal
            off = np.hypot(np.angle(np.exp(1j * (gy - yaw))), gp - pitch)
            if off > HINT_REACHED and t - since < HINT_TIMEOUT_S:
                return np.degrees(gy), np.degrees(gp)

        # candidates: pan by d_yaw about world up, tilt to p_goal about the device's own Y
        d_yaw, p_goal = np.meshgrid(np.radians(np.arange(-120, 121, 10)),
                                    np.linspace(-HINT_PITCH, HINT_PITCH, 15))
        d_yaw, p_goal = d_yaw.ravel(), p_goal.ravel()
        # far enough to be worth a target; big pans only to near level (tilted, the legs are in the way)
        ok = (np.hypot(d_yaw, p_goal - pitch) >= HINT_MIN_MOVE) & (
            (np.abs(d_yaw) <= HINT_PAN_TILTED) | (np.abs(p_goal) <= HINT_PAN_PITCH))
        d_yaw, p_goal = d_yaw[ok], p_goal[ok]
        d_pitch = p_goal - pitch
        s = np.linspace(0, 1, 8)[1:]          # points along the path
        a = d_yaw[:, None] * s                # (C, m)
        b = -d_pitch[:, None] * s             # look up = rotate about Y by minus
        ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
        z, o = np.zeros_like(a), np.ones_like(a)
        Rz = np.stack([np.stack([ca, -sa, z], -1), np.stack([sa, ca, z], -1), np.stack([z, z, o], -1)], -2)
        Ry = np.stack([np.stack([cb, z, sb], -1), np.stack([z, o, z], -1), np.stack([-sb, z, cb], -1)], -2)
        path = Rz @ R_now @ Ry                # (C, m, 3, 3)
        seconds = np.hypot(d_yaw, d_pitch) / HINT_SPEED + 0.5
        w = (seconds - 0.5) * MAG_RATE_HZ / path.shape[1]  # samples each path point stands for
        n = len(self.samples)
        new_mean = (n * mean + w[:, None, None] * path.sum(axis=1)) / (n + w * path.shape[1])[:, None, None]
        sv = np.linalg.svd(new_mean, compute_uv=False)
        gain = self._motion(1.0 - sv[:, 0] ** 2, 1.0 - sv[:, 1] ** 2) - self._motion(least, second)
        best = int(np.argmax(gain / seconds))
        self.goal = (np.angle(np.exp(1j * (yaw + d_yaw[best]))), p_goal[best], t)
        return np.degrees(self.goal[0]), np.degrees(self.goal[1])

    def try_fit(self):
        """(A, c, rms_deg) when enough data fits well, else None."""
        if self.progress < 1.0:
            return None
        A, c, rms = fit(*self._arrays())
        self.last_rms = rms
        return (A, c, rms) if rms <= MAX_RMS_DEG else None
