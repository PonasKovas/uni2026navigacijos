"""Packets -> one time-ordered stream of IMU and magnetometer samples, with times and
calibrations applied. No filtering, no state beyond the timing.

IMU times: the MPU runs on its own clock, so its samples are timed by a running line fit of
sample number against imu_t_us (MCU time of the newest sample, jittery by up to one period).
The sample counter only counts samples that arrived, so the fit starts over after a gap.
Magnetometer samples carry their own MCU timestamps.

IMU vectors come out in the device's axes: +X where it looks (the IMU's -X), Z up as the IMU's.
"""

import collections
from dataclasses import dataclass

import numpy as np

from lib import navlink

FIT_WINDOW_S = 20.0    # timing fit over this much data
FIT_MIN_S = 3.0        # below this, trust the period from before
MAX_RATE_ERROR = 0.02  # the MPU's clock is never further off than this from nominal

# IMU axes -> device axes (diagonal, so a per-axis sign): the IMU is mounted facing backwards
IMU_TO_DEVICE = np.array([-1.0, -1.0, 1.0])


@dataclass
class ImuSample:
    t: float              # s, MCU time
    dt: float             # s since the previous IMU sample (one period in a run, the gap after one)
    gap: bool             # data was lost right before this sample
    gyro: np.ndarray      # rad/s, device axes, raw: bias NOT removed
    accel: np.ndarray     # g, device axes, with the MCU's accelerometer calibration if it has one
    temp_c: float


@dataclass
class MagSample:
    t: float              # s, MCU time (middle of the measurement)
    field: np.ndarray     # µT, hard-iron corrected, in the MAGNETOMETER's axes
    expected_ut: float    # field strength the calibration expects
    usable: bool          # calibrated, not over range. The MCU's "disturbed" flag is NOT used: it
                          # judges with the MCU's hard-iron offset, which can be a few µT off on the
                          # tripod. The host corrects that offset and judges for itself.
    gap: bool             # samples were lost right before this one


class Stream:
    def __init__(self):
        self.fit = collections.deque()  # (sample number of the packet's last sample, imu_t_us in s)
        self.period = None              # s, MPU sample period as fitted
        self.last_imu_t = None
        self.accel_calibrated = None    # True if the MCU has an accel calibration (accel is calibrated)

    def feed(self, pkt):
        """All samples of one packet, sorted by time."""
        out = self._imu(pkt) + self._mag(pkt)
        out.sort(key=lambda s: s.t)
        return out

    def _imu(self, pkt):
        n = pkt.n_imu
        if n == 0:
            return []
        nominal = 1.0 / pkt.imu_rate_hz
        gap = bool(pkt.flags & navlink.FLAG_IMU_GAP_BEFORE) or self.last_imu_t is None
        if gap:
            self.fit.clear()
        last_seq = pkt.imu_seq0 + n - 1
        t_last = pkt.imu_t_us * 1e-6
        self.fit.append((last_seq, t_last))
        while self.fit[-1][1] - self.fit[0][1] > FIT_WINDOW_S:
            self.fit.popleft()

        if self.fit[-1][1] - self.fit[0][1] >= FIT_MIN_S:
            seq, t = np.array(self.fit).T
            slope, intercept = np.polyfit(seq - seq[-1], t, 1)
            self.period = float(np.clip(slope, nominal * (1 - MAX_RATE_ERROR), nominal * (1 + MAX_RATE_ERROR)))
            # the line at this packet's last sample, with the clamped slope
            t_last = float(np.mean(t - (seq - seq[-1]) * self.period))
        period = self.period or nominal
        times = t_last - (n - 1 - np.arange(n)) * period

        accel = pkt.accel_g_cal
        self.accel_calibrated = accel is not None
        if accel is None:
            accel = pkt.accel_g
        accel = accel * IMU_TO_DEVICE
        gyro = np.radians(pkt.gyro_dps) * IMU_TO_DEVICE
        temps = pkt.temp_c

        out = []
        for i in range(n):
            if i == 0 and self.last_imu_t is not None:
                dt = times[0] - self.last_imu_t
                if not gap or dt <= 0:
                    dt = period  # in a run the fit decides, not the jitter between packets
            else:
                dt = period
            out.append(ImuSample(float(times[i]), float(dt), gap and i == 0, gyro[i], accel[i], float(temps[i])))
        self.last_imu_t = float(times[-1])
        return out

    def _mag(self, pkt):
        if pkt.n_mag == 0:
            return []
        to_ut = 100.0 / pkt.mag_lsb_per_gauss
        calibrated = pkt.mag_cal_status != 0
        center = np.array(pkt.mag_cal_center, dtype=float)
        expected = pkt.mag_cal_radius * to_ut
        out = []
        for s in pkt.mag:
            out.append(MagSample(
                t=s["t_us"] * 1e-6,
                field=(s["xyz"].astype(float) - center) * to_ut,
                expected_ut=expected,
                usable=calibrated and not (s["flags"] & navlink.FLAG_MAG_OVERFLOW),
                gap=bool(s["flags"] & navlink.FLAG_MAG_GAP_BEFORE),
            ))
        return out
