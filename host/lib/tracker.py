"""Raw packets in, a live orientation (and ToF frames placed with it) out: the pieces wired
together. Usable live (LiveTracker, a background thread) or on recorded packets (PoseTracker.feed).

Start: hold still for STILL_S. That gives the gyro bias and pitch/roll; yaw starts at 0.
Then the filter runs on gyro + accelerometer. Whenever the device stands still again, the mean
gyro reading over that time is taken as the bias (very slow motion counts as still), and the
orientation is held: no gyro integration, no magnetometer pull, only the accelerometer's tilt.
The magnetometer joins once its rotation into the device axes is fitted (mag_alignment): turn
the device about two axes (pan and tilt) for that. Until then yaw is gyro only.
"""

import collections
import threading
import time

import numpy as np

from lib import mag_alignment, navlink, room_map, tof
from lib.attitude import Attitude
from lib.room_map import RoomMap
from lib.stream import ImuSample, MagSample, Stream

STILL_S = 2.0
STILL_GYRO_STD = np.radians(0.3)   # rad/s per axis
STILL_ACCEL_STD = 0.01             # g per axis
STILL_WINDOW_S = 0.5               # while running: still if this much data is steady, then
STILL_MAX_RATE = np.radians(1.0)   #   and its mean rate is this close to the bias: that mean IS the bias
STILL_CHECK_EVERY = 50             # IMU samples between still checks (4 per second)
STILL_EXIT_RATE = np.radians(0.5)  # while still, one sample turning faster than this ends it (noise ~0.03)
ACCEL_EVERY = 4                    # accel update on every 4th IMU sample (50 Hz is plenty)
FIT_EVERY_S = 1.0                  # alignment fit attempts while collecting
TARGET_EVERY_S = 0.2               # turn-to target updates while collecting
ORIENTATION_KEEP_S = 1.0           # orientation history for placing ToF frames at their own time


def _yaw_pitch_deg(R):
    """(yaw, pitch) in degrees of where the device looks (its +X)."""
    return np.degrees([np.arctan2(R[1, 0], R[0, 0]), np.arcsin(np.clip(R[2, 0], -1, 1))])


class PoseTracker:
    def __init__(self):
        self.stream = Stream()
        self.filter = None
        self.still = collections.deque()         # (t, gyro, accel) while waiting to start
        self.recent = collections.deque()        # (t, gyro, accel) of the last STILL_WINDOW_S, while running
        self.is_still = False
        self.n_imu = 0
        self.t = None
        self.orientations = collections.deque()  # (t, R) of every IMU sample, ORIENTATION_KEEP_S
        self.tof_pending = []                    # (t, zones) waiting for the IMU data to reach t
        self.last_vl53_seq = None

        # magnetometer -> device axes, None until fitted
        self.align_R = None
        self.align_offset = np.zeros(3)  # leftover hard-iron offset found by the fit, µT
        self.collector = mag_alignment.Collector()
        self.align_target = None         # (yaw, pitch) deg to turn to next while collecting
        self.next_target_t = 0.0
        self.next_fit_t = None

    # ---------------------------------------------------------------------------------- input
    @property
    def ready(self):
        """Orientation fully set up: started, and the magnetometer joined."""
        return self.filter is not None and self.align_R is not None

    def feed(self, pkt):
        """Returns the ToF frames now placed: [(t, R device -> world at t, zones)]."""
        for s in self.stream.feed(pkt):
            if isinstance(s, ImuSample):
                self._imu(s)
            else:
                self._mag(s)
        if pkt.vl53_seq != self.last_vl53_seq:
            self.last_vl53_seq = pkt.vl53_seq
            self.tof_pending.append((pkt.vl53_t_us * 1e-6 - tof.FRAME_DELAY_S, pkt.zones.copy()))
        return self._place_tof()

    def _place_tof(self):
        placed, waiting = [], []
        for t, zones in self.tof_pending:
            if self.t is not None and t > self.t:
                waiting.append((t, zones))
            elif self.orientations and t >= self.orientations[0][0]:
                times = np.array([o[0] for o in self.orientations])
                i = min(int(np.searchsorted(times, t)), len(times) - 1)
                placed.append((t, self.orientations[i][1], zones))
            # else: from before the start or across a gap, no orientation for it
        self.tof_pending = waiting[-10:]
        return placed

    def _imu(self, s: ImuSample):
        self.t = s.t
        if self.filter is None:
            self._wait_still(s)
            return
        f = self.filter
        if self.is_still and np.linalg.norm(s.gyro - f.bias) > STILL_EXIT_RATE:
            self.is_still = False  # moving again: right away, not at the next check
        # held while still: what the gyro shows then is bias and noise
        f.predict(s.dt, f.bias if self.is_still else s.gyro)
        if s.gap:
            self.orientations.clear()
        self.orientations.append((s.t, f.R))
        while s.t - self.orientations[0][0] > ORIENTATION_KEEP_S:
            self.orientations.popleft()
        self._check_still(s)
        self.n_imu += 1
        if self.n_imu % ACCEL_EVERY == 0:
            f.update_accel(s.accel, s.gyro)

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
        full = self.still[-1][0] - self.still[0][0] >= STILL_S * 0.95
        n = len(self.still)
        if n < 20 or (n % 10 and not full):
            return  # judged every 10 samples while filling, every sample once full
        g = np.array([x[1] for x in self.still])
        a = np.array([x[2] for x in self.still])
        if g.std(axis=0).max() > STILL_GYRO_STD or a.std(axis=0).max() > STILL_ACCEL_STD:
            self.still.clear()  # moved: start over (the progress shown goes back to 0)
            return
        if not full:
            return
        self.filter = Attitude(up_body=a.mean(axis=0), gyro_bias=g.mean(axis=0))
        self.next_fit_t = s.t + FIT_EVERY_S

    def _mag(self, s: MagSample):
        if self.filter is None or not s.usable:
            return
        f = self.filter
        if self.align_R is None:
            # collecting: the filter hasn't used the magnetometer yet, so the fit can't lean on it
            self.collector.mag(s.t, s.field, f.R)
            if s.t >= self.next_target_t:
                self.next_target_t = s.t + TARGET_EVERY_S
                self.align_target = self.collector.target(f.R)
            if s.t >= self.next_fit_t:
                self.next_fit_t = s.t + FIT_EVERY_S
                result = self.collector.try_fit()
                if result is not None:
                    self.align_R, self.align_offset, _ = result
            return
        m = self.align_R @ (s.field - self.align_offset)
        if f.mag_ref is None:
            f.set_mag_reference(m)
        elif not self.is_still:
            f.update_mag(m, s.expected_ut)

    # --------------------------------------------------------------------------------- output
    def snapshot(self):
        """Everything a display needs, as plain values."""
        f = self.filter
        snap = {
            "started": f is not None,
            "still_progress": 0.0,
            "accel_calibrated": self.stream.accel_calibrated,
        }
        if f is None:
            if self.still:
                snap["still_progress"] = min((self.still[-1][0] - self.still[0][0]) / STILL_S, 1.0)
            return snap
        snap["R"] = f.R
        if self.align_R is None:
            rs = self.collector._arrays()[0] if self.collector.samples else np.zeros((0, 3, 3))
            snap.update({
                "align_progress": self.collector.progress,
                "align_last_rms_deg": self.collector.last_rms,
                "align_target": self.align_target,
                "align_now": _yaw_pitch_deg(f.R),
                "align_track": np.array([_yaw_pitch_deg(R) for R in rs]).reshape(-1, 2),  # the data so far
            })
        return snap


class LiveTracker:
    """PoseTracker + RoomMap in a background thread, on the serial link (every packet recorded
    to `record` if given) or replaying a recording at its own pace. snapshot() from any thread."""

    MAG_TRAIL = 600  # raw magnetometer samples kept for display, 12 s

    def __init__(self, port=navlink.PORT, replay=None, record=None):
        self.tracker = PoseTracker()
        self.room = RoomMap()
        self.lock = threading.Lock()
        self.running = True
        self.error = None
        self.last_pkt = None
        self.mag_trail = collections.deque(maxlen=self.MAG_TRAIL)  # µT, raw sensor axes
        self.paused = False  # scanning paused (to move the tripod): no points added, pose still tracked
        self.scan = 1        # scan number since start; all scans share one world frame (same yaw 0)
        source = self._replay(replay) if replay else self._serial(port, record)
        self.thread = threading.Thread(target=self._run, args=(source,), daemon=True)
        self.thread.start()

    def _serial(self, port, record):
        recorder = navlink.Recorder(record, port=port) if record else None
        try:
            with navlink.open_port(port) as ser:
                for pkt in navlink.read_packets(ser):
                    if recorder:
                        recorder.packet(pkt)
                    yield pkt
        finally:
            if recorder:
                recorder.close()

    def _replay(self, path):
        _, packets, _ = navlink.load_recording(path)
        t0 = time.monotonic() - packets[0].host_t if packets else 0.0
        for pkt in packets:
            wait = t0 + pkt.host_t - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            yield pkt
        print(f"įrašas baigėsi ({len(packets)} paketų)")

    def _run(self, source):
        try:
            for pkt in source:
                if not self.running:
                    break
                with self.lock:
                    frames = self.tracker.feed(pkt)
                    self.last_pkt = pkt
                    self.mag_trail.extend(pkt.mag_ut)
                    if self.tracker.ready and not self.paused:
                        for _, R, zones in frames:
                            self.room.add(R, *tof.points(zones))
        except Exception as e:  # shown by the display, not lost in a dead thread
            self.error = f"{type(e).__name__}: {e}"
        finally:
            source.close()

    def snapshot(self, room=False):
        """The tracker's snapshot plus the raw view; with room=True also the map (copies arrays)."""
        with self.lock:
            snap = self.tracker.snapshot()
            snap["ready"] = self.tracker.ready
            snap["pkt"] = self.last_pkt
            snap["mag_trail"] = np.array(self.mag_trail) if self.mag_trail else np.zeros((0, 3))
            snap["map_frames"] = self.room.frames
            snap["paused"] = self.paused
            snap["scan"] = self.scan
            if room:
                snap["room"] = self.room.snapshot()
        snap["error"] = self.error
        return snap

    def clear_map(self):
        with self.lock:
            self.room.clear()

    def save_scan(self, directory, stem):
        """The current scan's points to directory/<stem>_<scan nr>.ply. Returns the path, None if empty."""
        with self.lock:
            points, target, _ = self.room.snapshot()
            frames, scan = self.room.frames, self.scan
        if not len(points):
            return None
        path = directory / f"{stem}_{scan}.ply"
        room_map.save_ply(path, points, target, comments=[
            f"navigacijos map_room.py scan {scan}, {frames} ToF frames",
            "world frame: Z up, X = yaw 0 (where the device pointed at the start of the session),",
            "origin = the tripod pivot at this scan's position. Scans of one session share the rotation,",
            "not the origin: a moved tripod shifts it (find the shift by matching overlapping parts)",
        ])
        return path

    def save_or_next(self, directory, stem):
        """Scanning: save the scan and pause (no new points, the orientation keeps tracking while
        the tripod is moved); returns the path, None if there was nothing to save. Paused: start
        the next scan from an empty map; returns None."""
        with self.lock:
            paused = self.paused
        if not paused:
            path = self.save_scan(directory, stem)
            with self.lock:
                self.paused = True
            return path
        with self.lock:
            self.room.clear()
            self.scan += 1
            self.paused = False
        return None

    def stop(self):
        self.running = False
