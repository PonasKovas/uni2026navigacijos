"""Rotation from the magnetometer's axes into the device's (the IMU's, turned to face front; see stream), found from motion on the host.

The magnetometer sits on its own board, mounted at some angle to the IMU (maybe even with its
axes mirrored), and the setup changes between runs, so this is fitted at every start: no
storing on the MCU. The last run's result is kept in a local file and used right away once the
motion so far agrees with it.

Model: the orientation filter (gyro + accelerometer, no magnetometer) gives R_k, IMU -> world, at
every magnetometer sample m_k. The earth's field is one constant vector b in the world:
    R_k @ A @ (m_k - c) = b
A = the rotation wanted, c = what is left of the hard-iron offset after the MCU's calibration
(a µT or two off already costs degrees). Fit: alternate (b, c) = linear least squares and
A = best rotation (Procrustes, SVD). Coarse search first from all 48 axis-aligned orientations
(24 rotations, 24 mirrored) without c, then the best one refined with c.
Needs the field seen from different directions: turning about two axes (pan and tilt) is enough.
The model can't tell A from -A (and b from -b): physics does, the field points down here (+70 deg
inclination), so b must point against world up.
"""

import collections
import datetime
import itertools
import json
import pathlib

import numpy as np

from lib.rotations import angle_between

DEFAULT_FILE = pathlib.Path(__file__).resolve().parent.parent / "mag_alignment.json"

WINDOW_S = 40.0          # fit over this much data
FIT_POINTS = 400         # fit on at most this many samples (evenly picked)
MIN_SAMPLES = 150        # 3 s of magnetometer data
SPREAD_NEEDED = 0.02     # 2nd eigenvalue of the field directions' covariance (~ +-14 deg spread)
MAX_RMS_DEG = 6.0        # a fit must explain the data this well
SAME_DEG = 2.0           # a new fit within this of the stored one confirms it
CHECK_PROGRESS = 0.5     # confirming a stored rotation needs only this much of a full fit's data
OFFSET_RIDGE = 0.02      # keeps c near 0 unless the data clearly wants it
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
    """rs: (N, 3, 3) IMU -> world rotations, ms: (N, 3) fields. Returns (A, c, rms_deg)."""
    coarse = min((_refine(rs, ms, a0, 6, False) for a0 in AXIS_ORIENTATIONS), key=lambda r: r[3])
    A, c, b, rms = _refine(rs, ms, coarse[0], 30, True)
    if b @ E_Z > 0:
        A = -A
    return A, c, rms



class Collector:
    """Gathers (orientation, field) pairs while the device moves; fits when there is enough."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.samples = collections.deque()  # (t, R, m)
        self.last_rms = None                # of the last attempt, to show why it didn't take

    def mag(self, t, field, R):
        """field: hard-iron corrected, magnetometer axes. R: IMU -> world from the filter."""
        self.samples.append((t, R, field))
        while t - self.samples[0][0] > WINDOW_S:
            self.samples.popleft()

    @property
    def progress(self):
        """0..1: how far the collected field directions are from enough."""
        if len(self.samples) < 10:
            return 0.0
        m = np.array([s[2] for s in self.samples])
        u = m / np.linalg.norm(m, axis=1, keepdims=True)
        spread = np.sort(np.linalg.eigvalsh(np.cov(u.T)))[1]
        return float(min(spread / SPREAD_NEEDED, 1.0) * min(len(m) / MIN_SAMPLES, 1.0))

    def _arrays(self):
        pick = np.linspace(0, len(self.samples) - 1, min(len(self.samples), FIT_POINTS)).astype(int)
        return (np.array([self.samples[i][1] for i in pick]),
                np.array([self.samples[i][2] for i in pick]))

    def try_fit(self, min_progress=1.0):
        """(A, c, rms_deg) when enough data fits well, else None."""
        if self.progress < min_progress:
            return None
        A, c, rms = fit(*self._arrays())
        self.last_rms = rms
        return (A, c, rms) if rms <= MAX_RMS_DEG else None


def load(path=DEFAULT_FILE):
    """The last run's rotation, None if there is no usable file."""
    try:
        d = json.loads(pathlib.Path(path).read_text())
        R = np.array(d["R"], dtype=float)
    except (OSError, ValueError, KeyError):
        return None
    if R.shape != (3, 3) or not np.allclose(R @ R.T, np.eye(3), atol=1e-3):
        return None
    return R


def save(R, rms_deg, n_samples, path=DEFAULT_FILE):
    doc = {
        "type": "magnetometer -> IMU axes rotation (field_imu = R @ field_mag)",
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "R": np.round(R, 6).tolist(),
        "mirrored": bool(np.linalg.det(R) < 0),
        "rms_deg": round(rms_deg, 3),
        "samples": n_samples,
    }
    text = json.dumps(doc, indent=2)
    pathlib.Path(path).write_text(text + "\n")


def same(a, b):
    """True if two alignments agree within SAME_DEG (and are both mirrored or both not)."""
    if np.sign(np.linalg.det(a)) != np.sign(np.linalg.det(b)):
        return False
    return np.degrees(angle_between(a, b)) <= SAME_DEG
