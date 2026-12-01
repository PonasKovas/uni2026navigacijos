"""Raw packets in, a live orientation out: the pieces wired together. Usable live (LiveTracker,
a background thread on the serial link) or on recorded packets (PoseTracker.feed).

Start: hold still for STILL_S. That gives the gyro bias and pitch/roll; yaw starts at 0.
Then the filter runs on gyro + accelerometer. Whenever the device stands still again, the mean
gyro reading over that time is taken as the bias (very slow motion counts as still). The magnetometer joins once its rotation into the
IMU axes is known for this run, fitted against the filter's orientation: the last run's
(mag_alignment.json) once the motion so far agrees with it, else a fit from scratch (needs twice
as much). Turn the device about two axes (pan and
tilt) for that. Until then yaw is gyro only: an unchecked rotation could be from another setup.
"""

import collections
import threading

import numpy as np

from lib import mag_alignment, navlink
from lib.attitude import Attitude
from lib.rotations import yaw_pitch_roll
from lib.stream import ImuSample, MagSample, Stream

STILL_S = 2.0
STILL_GYRO_STD = np.radians(0.3)  # rad/s per axis
STILL_ACCEL_STD = 0.01            # g per axis
STILL_WINDOW_S = 0.5              # while running: still if this much data is steady, then
STILL_MAX_RATE = np.radians(1.0)  #   and its mean rate is this close to the bias: that mean IS the bias
STILL_CHECK_EVERY = 50            # IMU samples between still checks (4 per second)
ACCEL_EVERY = 4                   # accel update on every 4th IMU sample (50 Hz is plenty)
HISTORY_S = 60.0
HISTORY_EVERY = 4                 # pose history at 50 Hz
FIT_EVERY_S = 1.0                 # alignment fit attempts while collecting


class PoseTracker:
    def __init__(self, alignment_file=mag_alignment.DEFAULT_FILE, use_mag=True):
        self.use_mag = use_mag
        self.alignment_file = alignment_file
        self.stream = Stream()
        self.filter = None
        self.still = collections.deque()  # (gyro, accel) while waiting to start
        self.recent = collections.deque()  # (t, gyro, accel) of the last STILL_WINDOW_S, while running
        self.is_still = False
        self.n_imu = 0
        self.t = None
        self.history = collections.deque()  # (t, yaw, pitch, roll)
        self.last_mag_t = None
        self.mag_field_imu = None           # last usable field in IMU axes, µT

        # magnetometer -> IMU alignment
        self.align_R = mag_alignment.load(alignment_file)
        self.align_status = "stored" if self.align_R is not None else "none"  # -> confirmed / fitted
        self.align_rms = None
        self.align_offset = np.zeros(3)     # leftover hard-iron offset found by the fit, µT
        self.collector = mag_alignment.Collector()
        self.next_fit_t = None

    # ---------------------------------------------------------------------------------- input
    def feed(self, pkt):
        for s in self.stream.feed(pkt):
            if isinstance(s, ImuSample):
                self._imu(s)
            else:
                self._mag(s)

    def _imu(self, s: ImuSample):
        self.t = s.t
        if self.filter is None:
            self._wait_still(s)
            return
        f = self.filter
        f.predict(s.dt, s.gyro)
        self._check_still(s)
        self.n_imu += 1
        if self.n_imu % ACCEL_EVERY == 0:
            f.update_accel(s.accel, s.gyro)
        if self.n_imu % HISTORY_EVERY == 0:
            self.history.append((s.t, *yaw_pitch_roll(f.R)))
            while self.history[-1][0] - self.history[0][0] > HISTORY_S:
                self.history.popleft()

    def _check_still(self, s: ImuSample):
        if s.gap:
            self.recent.clear()
        self.recent.append((s.t, s.gyro, s.accel))
        while self.recent[-1][0] - self.recent[0][0] > STILL_WINDOW_S:
            self.recent.popleft()
        if self.n_imu % STILL_CHECK_EVERY:
            return
        g = np.array([x[1] for x in self.recent])
        a = np.array([x[2] for x in self.recent])
        f = self.filter
        self.is_still = bool(
            self.recent[-1][0] - self.recent[0][0] >= STILL_WINDOW_S * 0.95
            and g.std(axis=0).max() <= STILL_GYRO_STD and a.std(axis=0).max() <= STILL_ACCEL_STD
            and np.linalg.norm(g.mean(axis=0) - f.bias) <= STILL_MAX_RATE)
        if self.is_still:
            f.update_still(g.mean(axis=0))

    def _wait_still(self, s: ImuSample):
        if s.gap:
            self.still.clear()
        self.still.append((s.t, s.gyro, s.accel))
        while self.still[-1][0] - self.still[0][0] > STILL_S:
            self.still.popleft()
        if self.still[-1][0] - self.still[0][0] < STILL_S * 0.95:
            return
        g = np.array([x[1] for x in self.still])
        a = np.array([x[2] for x in self.still])
        if g.std(axis=0).max() > STILL_GYRO_STD or a.std(axis=0).max() > STILL_ACCEL_STD:
            return
        self.filter = Attitude(up_body=a.mean(axis=0), gyro_bias=g.mean(axis=0))
        self.next_fit_t = s.t + FIT_EVERY_S

    def _mag(self, s: MagSample):
        if self.filter is None:
            return
        if not s.usable or not self.use_mag:
            return
        f = self.filter
        self.last_mag_t = s.t
        if self.align_status in ("none", "stored"):
            self.collector.mag(s.t, s.field, f.R)
            if s.t >= self.next_fit_t:
                self.next_fit_t = s.t + FIT_EVERY_S
                self._try_alignment()
        if self.align_status not in ("confirmed", "fitted"):
            return
        m = self.align_R @ (s.field - self.align_offset)
        self.mag_field_imu = m
        if f.mag_ref is None:
            f.set_mag_reference(m)
        else:
            f.update_mag(m, s.expected_ut)

    def _try_alignment(self):
        # the last run's rotation is confirmed by a fit on half the data landing on it
        stored = self.align_status == "stored"
        result = self.collector.try_fit(mag_alignment.CHECK_PROGRESS if stored else 1.0)
        if result is None:
            return
        R, offset, rms = result
        if stored and mag_alignment.same(self.align_R, R):
            self.align_status = "confirmed"
        elif self.collector.progress < 1.0:
            return  # disagrees: decide on the full data
        else:
            # new or changed setup: the heading reference was made with the old rotation
            self.align_status = "fitted"
            self.filter.mag_ref = None
        self.align_R, self.align_offset, self.align_rms = R, offset, rms
        mag_alignment.save(R, rms, len(self.collector.samples), self.alignment_file)

    # -------------------------------------------------------------------------------- actions
    def zero_yaw(self):
        if self.filter is not None:
            self.filter.rezero_yaw()

    def redo_alignment(self):
        """Fit the magnetometer alignment again from the coming motion (the current one stays in use)."""
        self.align_status = "stored" if self.align_R is not None else "none"
        self.collector.reset()

    # --------------------------------------------------------------------------------- output
    def snapshot(self):
        """Everything a display needs, as plain values."""
        f = self.filter
        snap = {
            "t": self.t,
            "started": f is not None,
            "still_progress": 0.0,
            "align_status": self.align_status,
            "align_rms_deg": self.align_rms,
            "align_progress": self.collector.progress,
            "align_last_rms_deg": self.collector.last_rms,
            "align_offset_ut": self.align_offset,
            "align_mirrored": None if self.align_R is None else bool(np.linalg.det(self.align_R) < 0),
            "accel_calibrated": self.stream.accel_calibrated,
            "history": list(self.history),
        }
        if f is None:
            if self.still:
                snap["still_progress"] = min((self.still[-1][0] - self.still[0][0]) / STILL_S, 1.0)
            return snap
        snap.update({
            "R": f.R,
            "ypr": yaw_pitch_roll(f.R),
            "sigma_deg": f.sigma_deg,
            "bias_dps": np.degrees(f.bias),
            "mag_on": f.mag_ref is not None,
            "use_mag": self.use_mag,
            "still": self.is_still,
            "accel_stats": tuple(f.stats["accel"]),
            "mag_stats": tuple(f.stats["mag"]),
        })
        return snap


class LiveTracker:
    """PoseTracker on the serial link in a background thread. snapshot() from any thread."""

    def __init__(self, port=navlink.PORT, **kw):
        self.tracker = PoseTracker(**kw)
        self.lock = threading.Lock()
        self.running = True
        self.error = None
        self.last_pkt = None
        self.thread = threading.Thread(target=self._run, args=(port,), daemon=True)
        self.thread.start()

    def _run(self, port):
        try:
            with navlink.open_port(port) as ser:
                for pkt in navlink.read_packets(ser):
                    if not self.running:
                        break
                    with self.lock:
                        self.tracker.feed(pkt)
                        self.last_pkt = pkt
        except Exception as e:  # shown by the display, not lost in a dead thread
            self.error = f"{type(e).__name__}: {e}"

    def snapshot(self):
        with self.lock:
            snap = self.tracker.snapshot()
            snap["pkt"] = self.last_pkt
        snap["error"] = self.error
        return snap

    def zero_yaw(self):
        with self.lock:
            self.tracker.zero_yaw()

    def redo_alignment(self):
        with self.lock:
            self.tracker.redo_alignment()

    def stop(self):
        self.running = False
