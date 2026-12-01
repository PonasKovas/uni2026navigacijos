"""Shared host-side link to the firmware: wire format, framing, CRC check, request loop.

Wire format is documented in src/main.rs. One packet per request byte.
"""

import datetime
import gzip
import json
import pathlib
import struct
import sys
import time
import zlib
from dataclasses import dataclass

import numpy as np
import serial

PORT = "/dev/ttyACM0"
BAUDRATE = 921600
REQ_BYTE = b"\x23"  # 0x23 ('#')
SAVE_MAG_CAL_BYTE = b"S"  # save the magnetometer calibration in use to EEPROM (if confirmed)
ACCEL_CAL_BYTE = b"A"     # + 13 f32 (offset, inverse row-major, temp) + CRC-32: store on the MCU

# --- Wire Format Definitions ---
MAGIC = b"NAV4"
HEADER_FMT = "<4sIQQIHHHHHHHHHHHHHH3hHHHBBBBHBB3f9ff"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 128 bytes
N_TARGETS = 2                              # per zone, as the firmware is built
ZONES_SIZE = 64 * N_TARGETS * 2            # 256 bytes (i16 each)
SAMPLE_SIZE = 14                           # 7 * i16 (ax, ay, az, gx, gy, gz, temp)
MAG_DTYPE = np.dtype([("t_us", "<u8"), ("xyz", "<i2", (3,)), ("flags", "<u2")])
MAG_SAMPLE_SIZE = MAG_DTYPE.itemsize       # 16 bytes
CRC_SIZE = 4
MAX_N_IMU = 128                            # sanity limit, firmware MAX_BATCH is 64
MAX_N_MAG = 32                             # sanity limit, firmware MAX_BATCH is 16

FLAG_IMU_GAP_BEFORE = 1 << 0  # data lost right before the first IMU sample
FLAG_IMU_CLIPPED = 1 << 1     # an axis hit full scale in this batch
FLAG_IMU_BACKLOG = 1 << 2     # more samples waiting, next packet continues

# per mag sample
FLAG_MAG_GAP_BEFORE = 1 << 0  # samples lost right before this one
FLAG_MAG_OVERFLOW = 1 << 1    # some axis out of range, values not trustworthy

# magnetometer calibration state (header mag_cal_status)
MAG_CAL_STATUS = {0: "not calibrated", 1: "loaded from EEPROM", 2: "confirmed"}
MAG_CAL_FACES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")  # bit order of mag_cal_faces

REQUEST_TIMEOUT_S = 0.5  # no packet start seen for this long -> ask again
PACKET_TIMEOUT_S = 1.0   # packet started but never finished -> drop it and ask again


def temp_to_c(raw):
    """MPU-6050 die temperature from raw LSB."""
    return raw / 340.0 + 36.53


@dataclass
class Packet:
    host_t: float  # time.monotonic() when the packet was fully received
    vl53_seq: int
    vl53_t_us: int
    imu_t_us: int  # MCU time of the LAST imu sample
    imu_seq0: int  # absolute index of the first imu sample
    imu_lost: int  # cumulative, wraps at 2^16
    n_imu: int
    flags: int
    imu_rate_hz: int
    imu_resets: int
    imu_errors: int
    accel_lsb_per_g: int
    gyro_lsb_per_dps_x10: int
    imu_misaligned: int  # cumulative FIFO resets after a frame failed the alignment check
    zones: np.ndarray  # (64, N_TARGETS) i16 distances in mm, -1 = invalid
    imu: np.ndarray    # (n_imu, 7) i16 raw: ax ay az gx gy gz temp
    n_mag: int
    mag_rate_hz: int
    mag_lsb_per_gauss: int
    mag_lost: int    # cumulative
    mag_errors: int  # cumulative
    mag: np.ndarray  # (n_mag,) MAG_DTYPE: t_us (MCU time), xyz (raw LSB), flags
    # magnetometer calibration in use (raw LSB), and the running fit
    mag_cal_center: tuple  # (x, y, z); field = raw - center
    mag_cal_radius: int    # the field strength the calibration expects
    mag_cal_sigma: int     # center uncertainty of the running fit, None = no fit yet
    mag_cal_status: int    # see MAG_CAL_STATUS
    mag_cal_unsaved: bool  # differs from the EEPROM copy
    mag_cal_bins: int      # direction bins in the running fit, of 54
    mag_cal_faces: int     # bit i: face MAG_CAL_FACES[i] has enough bins
    tof_errors: int        # cumulative failed ToF reads (frame skipped)
    tof_reinits: int       # cumulative (wraps at 256): ToF power-cycled and re-initialised
    # accelerometer calibration stored on the MCU, None if it has none: a = inverse @ (raw_g - offset)
    accel_cal_offset: np.ndarray   # (3,) g
    accel_cal_inverse: np.ndarray  # (3, 3)
    accel_cal_temp_c: float        # sensor temperature when it was made
    raw: bytes       # the whole packet as received, CRC included

    @property
    def mag_gauss(self):
        """(n_mag, 3) field in gauss, raw sensor axes."""
        return self.mag["xyz"] / self.mag_lsb_per_gauss

    @property
    def mag_ut(self):
        """(n_mag, 3) field in µT (1 G = 100 µT), raw sensor axes."""
        return self.mag_gauss * 100.0

    @property
    def accel_scale(self):
        return float(self.accel_lsb_per_g) if self.accel_lsb_per_g > 0 else 16384.0

    @property
    def gyro_scale(self):
        return self.gyro_lsb_per_dps_x10 / 10.0 if self.gyro_lsb_per_dps_x10 > 0 else 65.5

    @property
    def accel_g(self):
        return self.imu[:, 0:3] / self.accel_scale

    @property
    def accel_g_cal(self):
        """Accel with the MCU's calibration applied, None if the MCU has none."""
        if self.accel_cal_offset is None:
            return None
        return (self.accel_g - self.accel_cal_offset) @ self.accel_cal_inverse.T

    @property
    def gyro_dps(self):
        """Raw gyro rates, bias NOT removed (that's up to the analysis)."""
        return self.imu[:, 3:6] / self.gyro_scale

    @property
    def temp_c(self):
        return temp_to_c(self.imu[:, 6].astype(np.float64))


def parse_packet(packet: bytes, host_t: float) -> Packet:
    """Parse one complete, CRC-checked packet."""
    if packet[:4] != MAGIC:
        raise ValueError(f"not a {MAGIC.decode()} packet: {packet[:4]!r} (old recording?)")
    h = struct.unpack(HEADER_FMT, packet[:HEADER_SIZE])
    n_imu, n_mag = h[6], h[14]
    zones = np.frombuffer(packet, dtype="<i2", count=64 * N_TARGETS, offset=HEADER_SIZE).reshape((64, N_TARGETS))
    imu_off = HEADER_SIZE + ZONES_SIZE
    imu = np.frombuffer(packet, dtype="<i2", count=n_imu * 7, offset=imu_off).reshape((n_imu, 7))
    mag = np.frombuffer(packet, dtype=MAG_DTYPE, count=n_mag, offset=imu_off + n_imu * SAMPLE_SIZE)
    return Packet(
        host_t=host_t,
        vl53_seq=h[1],
        vl53_t_us=h[2],
        imu_t_us=h[3],
        imu_seq0=h[4],
        imu_lost=h[5],
        n_imu=n_imu,
        flags=h[7],
        imu_rate_hz=h[8],
        imu_resets=h[9],
        imu_errors=h[10],
        accel_lsb_per_g=h[11],
        gyro_lsb_per_dps_x10=h[12],
        imu_misaligned=h[13],
        zones=zones,
        imu=imu,
        n_mag=n_mag,
        mag_rate_hz=h[15],
        mag_lsb_per_gauss=h[16],
        mag_lost=h[17],
        mag_errors=h[18],
        mag=mag,
        mag_cal_center=(h[19], h[20], h[21]),
        mag_cal_radius=h[22],
        mag_cal_sigma=None if h[23] == 0xFFFF else h[23],
        mag_cal_status=h[25],
        mag_cal_unsaved=bool(h[26] & 1),
        mag_cal_bins=h[27],
        mag_cal_faces=h[28],
        tof_errors=h[29],
        tof_reinits=h[31],
        accel_cal_offset=np.array(h[32:35]) if h[30] else None,
        accel_cal_inverse=np.array(h[35:44]).reshape(3, 3) if h[30] else None,
        accel_cal_temp_c=h[44] if h[30] else None,
        raw=packet,
    )


def open_port(port=PORT):
    return serial.Serial(port, BAUDRATE, timeout=0.1)


def _request(ser):
    ser.write(REQ_BYTE)
    ser.flush()
    return time.monotonic()


def read_packets(ser):
    """Generator: runs the request/response loop and yields every valid Packet.

    Handles magic resync, timeouts and CRC errors. The next packet is requested before
    yielding, so the MCU is already working on it while the caller processes this one.
    """
    buf = bytearray()
    ser.reset_input_buffer()
    last_req_time = _request(ser)

    while True:
        waiting = ser.in_waiting
        chunk = ser.read(waiting if waiting > 0 else 1)
        if chunk:
            buf.extend(chunk)

        # A sensor failed at boot: the firmware halted and answers every request with this line
        err = buf.find(b"ERR ")
        if err >= 0 and buf.find(b"\n", err) >= 0:
            line = bytes(buf[err:buf.find(b"\n", err)]).decode("ascii", "replace")
            raise RuntimeError(f"firmware sensor fault: {line}")

        # Search for packet magic sync
        idx = buf.find(MAGIC)
        if idx < 0:
            if err >= 0:
                del buf[:err]  # keep a partly received ERR line
            elif len(buf) > 3:
                del buf[:-3]
            if time.monotonic() - last_req_time > REQUEST_TIMEOUT_S:
                last_req_time = _request(ser)
            continue

        if idx > 0:
            del buf[:idx]

        # Wait for at least the full header
        if len(buf) < HEADER_SIZE:
            continue

        h = struct.unpack(HEADER_FMT, bytes(buf[:HEADER_SIZE]))
        n_imu, n_mag = h[6], h[14]
        if n_imu > MAX_N_IMU or n_mag > MAX_N_MAG:
            del buf[:4]
            continue

        total_packet_len = (
            HEADER_SIZE + ZONES_SIZE + n_imu * SAMPLE_SIZE + n_mag * MAG_SAMPLE_SIZE + CRC_SIZE
        )

        if len(buf) < total_packet_len:
            if time.monotonic() - last_req_time > PACKET_TIMEOUT_S:
                del buf[:4]
                last_req_time = _request(ser)
            continue

        packet = bytes(buf[:total_packet_len])
        del buf[:total_packet_len]
        host_t = time.monotonic()

        # Validate CRC-32 (IEEE / zlib)
        pkt_crc = struct.unpack("<I", packet[-CRC_SIZE:])[0]
        calc_crc = zlib.crc32(packet[:-CRC_SIZE]) & 0xFFFFFFFF
        if calc_crc != pkt_crc:
            print(f"[CRC Error] expected 0x{pkt_crc:08x}, got 0x{calc_crc:08x}", file=sys.stderr)
            last_req_time = _request(ser)
            continue

        last_req_time = _request(ser)
        yield parse_packet(packet, host_t)


# --- Recording file (written by Recorder) ---
#
# Gzip compressed when the name ends in .gz (Recorder always does that).
# b"NAVREC1\n", one UTF-8 JSON line of metadata, then records, all little-endian:
#   type (1 B: b"P" packet, b"M" mark) | host_t (f64, s since record start) | len (u32) | payload
# A packet payload is the whole wire packet byte for byte, a mark payload is a UTF-8 label.

REC_MAGIC = b"NAVREC1\n"
REC_HEADER_FMT = "<cdI"
REC_HEADER_SIZE = struct.calcsize(REC_HEADER_FMT)  # 13 bytes


def load_recording(path):
    """Returns (meta dict, packets, marks). marks is a list of (host_t, label)."""
    packets, marks = [], []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as f:
        if f.read(len(REC_MAGIC)) != REC_MAGIC:
            raise ValueError(f"{path}: not a recording")
        meta = json.loads(f.readline())
        while True:
            try:
                head = f.read(REC_HEADER_SIZE)
                if len(head) < REC_HEADER_SIZE:
                    break  # end of file (or a record cut off by a crash)
                kind, host_t, n = struct.unpack(REC_HEADER_FMT, head)
                payload = f.read(n)
            except (EOFError, zlib.error):
                break  # gzip stream cut off by a crash: keep what came before
            if len(payload) < n:
                break
            if kind == b"P":
                packets.append(parse_packet(payload, host_t))
            elif kind == b"M":
                marks.append((host_t, payload.decode("utf-8", "replace")))
    return meta, packets, marks


class Recorder:
    """Writes every packet to a gzip compressed recording, flushed every FLUSH_S so a crash loses
    little."""

    FLUSH_S = 5.0

    def __init__(self, path, **meta):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = gzip.open(self.path, "wb", compresslevel=6)
        self.t_ref = time.monotonic()
        self.last_flush = self.t_ref
        self.f.write(REC_MAGIC)
        meta = {"start_wall": datetime.datetime.now().isoformat(timespec="seconds"),
                "wire_magic": MAGIC.decode(), **meta}
        self.f.write(json.dumps(meta).encode() + b"\n")

    def packet(self, pkt):
        self.f.write(struct.pack(REC_HEADER_FMT, b"P", pkt.host_t - self.t_ref, len(pkt.raw)))
        self.f.write(pkt.raw)
        if pkt.host_t - self.last_flush > self.FLUSH_S:
            self.last_flush = pkt.host_t
            self.f.flush()

    def close(self):
        self.f.close()


def request_mag_cal_save(ser):
    """Ask the firmware to save the magnetometer calibration in use to EEPROM. No reply: the
    next packets show mag_cal_unsaved going False (only works while the status is confirmed)."""
    ser.write(SAVE_MAG_CAL_BYTE)
    ser.flush()


def upload_accel_cal(ser, offset, inverse, temp_c):
    """Send an accelerometer calibration to the MCU, which stores it in its EEPROM. No reply: the
    next packets carry it in accel_cal_* (see accel_cal_matches)."""
    payload = struct.pack("<13f", *offset, *np.asarray(inverse).ravel(), temp_c)
    ser.write(ACCEL_CAL_BYTE + payload + struct.pack("<I", zlib.crc32(payload)))
    ser.flush()


def accel_cal_matches(pkt, offset, inverse):
    """True if the packet carries this calibration (as f32, so compared loosely)."""
    return (
        pkt.accel_cal_offset is not None
        and np.allclose(pkt.accel_cal_offset, offset, rtol=0, atol=1e-6)
        and np.allclose(pkt.accel_cal_inverse, np.asarray(inverse), rtol=0, atol=1e-6)
    )
