"""Accelerometer 6-position calibration, live and guided.

    python calibrate_accel.py                 # writes calibration/6pos.calib.json
    python calibrate_accel.py -o other.json   # 'r' = start over, 'q' = quit
    python calibrate_accel.py --upload calibration/6pos.calib.json   # only send a saved one to the MCU

The result is written to the file and sent to the MCU, which keeps it in its EEPROM and reports
it in every packet (accel_cal_*), so the file is only a readable copy.

Put the board on a flat, level surface with each of its 6 sides up in turn (+X, -X, +Y, -Y,
+Z, -Z pointing up), still for a few seconds each. For the X and Y sides stand it on its edge,
best against something square (a box), so the side really points straight up. Which side is up
is detected by itself; each needs HOLD_S seconds of still data (a wobble only pauses it).

Model ("box" method): with gravity exactly along +-axis i,
    raw = matrix @ a + offset,   a = inverse @ (raw - offset)          (in g)
    offset = mean of the 6 side means,  matrix[:, i] = (mean(+i) - mean(-i)) / 2
so the offset, each axis' scale and the cross-axis terms come out. Sides held crooked show up as
non-orthogonal matrix columns (quality.non_orthogonality_deg).
"""

import argparse
import collections
import datetime
import json
import pathlib
import re
import sys
import threading

import matplotlib.animation as animation
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 - registers 3D projection
import numpy as np
import serial

from lib import navlink

DEFAULT_OUT = pathlib.Path(__file__).resolve().parent / "calibration" / "6pos.calib.json"

HOLD_S = 4.0             # still data needed per side
WINDOW_S = 0.5           # stillness is judged over this much data
ACCEL_STD_MAX_G = 0.015  # per axis, over the window
GYRO_STD_MAX_DPS = 0.5   # per axis, over the window (raw gyro: its bias doesn't matter here)
TILT_MAX_DEG = 35.0      # loose on purpose: an offset alone tilts the raw vector (0.44 g on Z: 26 deg)
NON_ORTHO_WARN_DEG = 2.0  # quality warning: sides probably not held square
UPLOAD_CONFIRM_PACKETS = 45  # ~3 s: the MCU must report the uploaded calibration by then

SIDES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
SIDE_AXIS = {s: ("XYZ".index(s[1]), 1 if s[0] == "+" else -1) for s in SIDES}

# --- look (light) ---
BG = "#f6f7fa"
PANEL = "#ffffff"
EDGE = "#d5d9e2"
TEXT = "#1f2330"
MUTED = "#6b7285"
PENDING = "#b8bdc9"
ACTIVE = "#d98a00"
DONE = "#1e9e57"
VECTOR = "#2f7fd8"
WARN = "#d64545"


class Side:
    def __init__(self):
        self.n = 0
        self.acc_sum = np.zeros(3)
        self.acc_sq = np.zeros(3)
        self.temp_sum = 0.0

    def add(self, acc, temp):
        self.n += len(acc)
        self.acc_sum += acc.sum(axis=0)
        self.acc_sq += (acc**2).sum(axis=0)
        self.temp_sum += float(temp.sum())

    @property
    def mean(self):
        return self.acc_sum / self.n

    @property
    def std(self):
        return np.sqrt(np.maximum(self.acc_sq / self.n - self.mean**2, 0.0))


class Calibration:
    """The logic, no plotting: feed it packets, read its state."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sides = {s: Side() for s in SIDES}
        self.need = None  # samples per side, set from the first packet's rate
        self.acc_win = collections.deque()
        self.gyro_win = collections.deque()
        self.win_len = None
        # live state for the display
        self.acc_now = np.array([0.0, 0.0, 1.0])
        self.up = None         # side closest to up, None if none within TILT_MAX_DEG
        self.tilt_deg = None   # angle between the raw vector and that side's axis
        self.acc_noise = 0.0   # worst axis std over the window, g
        self.gyro_noise = 0.0  # worst axis std over the window, dps
        self.still = False
        self.result = None
        self.saved_to = None
        self.upload = None  # "sending", "ok" or "failed" once the result is sent to the MCU
        self.upload_packets = 0

    def done(self, side):
        return self.need is not None and self.sides[side].n >= self.need

    @property
    def n_done(self):
        return sum(self.done(s) for s in SIDES)

    def progress(self, side):
        return 0.0 if self.need is None else min(self.sides[side].n / self.need, 1.0)

    def feed(self, pkt):
        if pkt.n_imu == 0:
            return
        if self.need is None:
            self.need = int(HOLD_S * pkt.imu_rate_hz)
            self.win_len = int(WINDOW_S * pkt.imu_rate_hz)
        acc, gyro, temp = pkt.accel_g, pkt.gyro_dps, pkt.temp_c
        if pkt.flags & navlink.FLAG_IMU_GAP_BEFORE:
            # data missing: the window would mix two moments
            self.acc_win.clear()
            self.gyro_win.clear()
        self.acc_win.extend(acc)
        self.gyro_win.extend(gyro)
        while len(self.acc_win) > self.win_len:
            self.acc_win.popleft()
            self.gyro_win.popleft()

        a = np.array(self.acc_win)
        g = np.array(self.gyro_win)
        self.acc_now = a[-len(acc):].mean(axis=0)
        self.acc_noise = float(a.std(axis=0).max())
        self.gyro_noise = float(g.std(axis=0).max())
        self.still = (
            len(a) >= self.win_len
            and self.acc_noise <= ACCEL_STD_MAX_G
            and self.gyro_noise <= GYRO_STD_MAX_DPS
        )

        m = a.mean(axis=0)
        axis = int(np.argmax(np.abs(m)))
        side = ("+" if m[axis] > 0 else "-") + "XYZ"[axis]
        self.tilt_deg = float(np.degrees(np.arccos(min(abs(m[axis]) / np.linalg.norm(m), 1.0))))
        self.up = side if self.tilt_deg <= TILT_MAX_DEG else None

        if self.still and self.up and not self.done(self.up) and self.result is None:
            s = self.sides[self.up]
            take = min(len(acc), self.need - s.n)
            s.add(acc[:take], temp[:take])
            if self.n_done == len(SIDES):
                self.result = solve(self.sides)


def solve(sides):
    means = {s: sides[s].mean for s in SIDES}
    offset = np.mean([means[s] for s in SIDES], axis=0)
    matrix = np.column_stack([(means["+" + c] - means["-" + c]) / 2 for c in "XYZ"])
    inverse = np.linalg.inv(matrix)

    # each axis' own midpoint: these should all equal the offset if the sides were exact opposites
    midpoints = np.array([(means["+" + c] + means["-" + c]) / 2 for c in "XYZ"])
    cols = matrix / np.linalg.norm(matrix, axis=0)

    def angle_off_90(i, j):
        return float(abs(90.0 - np.degrees(np.arccos(np.clip(cols[:, i] @ cols[:, j], -1, 1)))))

    side_info = {}
    for s in SIDES:
        a = inverse @ (means[s] - offset)
        i, sign = SIDE_AXIS[s]
        side_info[s] = {
            "samples": sides[s].n,
            "raw_mean_g": means[s],
            "raw_std_mg": sides[s].std * 1000,
            "calibrated_norm_g": float(np.linalg.norm(a)),
            "temp_c": sides[s].temp_sum / sides[s].n,
        }
    return {
        "offset": offset,
        "matrix": matrix,
        "inverse": inverse,
        "scale": np.linalg.norm(matrix, axis=0),
        "non_ortho": {"XY": angle_off_90(0, 1), "XZ": angle_off_90(0, 2), "YZ": angle_off_90(1, 2)},
        "midpoint_spread_mg": float(np.ptp(midpoints, axis=0).max() * 1000),
        "max_norm_error_mg": max(abs(v["calibrated_norm_g"] - 1) for v in side_info.values()) * 1000,
        "sides": side_info,
        "temp_c": float(np.mean([v["temp_c"] for v in side_info.values()])),
    }


def write_calibration(path, r, accel_lsb_per_g):
    def rnd(x, d):
        return np.round(np.asarray(x, dtype=float), d).tolist()

    doc = {
        "type": "accelerometer 6-position calibration",
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "model": "a = inverse @ (raw - offset), raw = raw_lsb / accel_lsb_per_g, all in g",
        "accel_lsb_per_g": accel_lsb_per_g,
        "temp_c": round(r["temp_c"], 2),
        "offset": rnd(r["offset"], 6),
        "inverse": rnd(r["inverse"], 6),
        "matrix": rnd(r["matrix"], 6),
        "quality": {
            "scale": rnd(r["scale"], 5),
            "non_orthogonality_deg": {k: round(v, 3) for k, v in r["non_ortho"].items()},
            "midpoint_spread_mg": round(r["midpoint_spread_mg"], 2),
            "max_norm_error_mg": round(r["max_norm_error_mg"], 2),
        },
        "sides": {
            s: {
                "samples": v["samples"],
                "raw_mean_g": rnd(v["raw_mean_g"], 5),
                "raw_std_mg": rnd(v["raw_std_mg"], 2),
                "calibrated_norm_g": round(v["calibrated_norm_g"], 5),
                "temp_c": round(v["temp_c"], 2),
            }
            for s, v in r["sides"].items()
        },
    }
    text = json.dumps(doc, indent=2, ensure_ascii=False)
    # innermost lists (vectors, matrix rows) on one line instead of one number per line
    text = re.sub(r"\[[^\[\]{}\"]*\]", lambda m: json.dumps(json.loads(m.group(0))), text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n")
    return doc


def upload_file(path, port):
    """Send a saved calibration file to the MCU and wait until it reports it. Exit code."""
    doc = json.loads(path.read_text())
    offset, inverse, temp_c = doc["offset"], doc["inverse"], doc["temp_c"]
    print(f"{path}: made {doc['created']} at {temp_c} °C, offset [g] {offset}")
    with navlink.open_port(port) as ser:
        for n, pkt in enumerate(navlink.read_packets(ser)):
            if n == 0:
                if pkt.accel_lsb_per_g != doc["accel_lsb_per_g"]:
                    print(f"made at {doc['accel_lsb_per_g']} LSB/g, the firmware runs {pkt.accel_lsb_per_g}: not sent")
                    return 1
                navlink.upload_accel_cal(ser, offset, inverse, temp_c)
            elif navlink.accel_cal_matches(pkt, offset, inverse):
                print("stored on the MCU")
                return 0
            elif n > UPLOAD_CONFIRM_PACKETS:
                print("the MCU did not report it back: not stored (see its log)")
                return 1


# ------------------------------------------------------------------------------------- display
def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("-o", "--out", type=pathlib.Path, default=DEFAULT_OUT)
    p.add_argument("--port", default=navlink.PORT)
    p.add_argument("--upload", type=pathlib.Path, metavar="FILE",
                   help="only send this saved calibration to the MCU, no live calibration")
    args = p.parse_args()
    if args.upload:
        sys.exit(upload_file(args.upload, args.port))

    cal = Calibration()
    lock = threading.Lock()
    state = {"running": True, "lsb_per_g": None, "error": None}

    def worker():
        try:
            with navlink.open_port(args.port) as ser:
                for pkt in navlink.read_packets(ser):
                    if not state["running"]:
                        break
                    with lock:
                        state["lsb_per_g"] = pkt.accel_lsb_per_g
                        cal.feed(pkt)
                        if cal.result is not None and cal.saved_to is None:
                            doc = write_calibration(args.out, cal.result, pkt.accel_lsb_per_g)
                            cal.saved_to = args.out
                            print(f"calibration written to {args.out}", file=sys.stderr)
                            # the file's (rounded) values, so the file and the MCU hold the same
                            sent = (doc["offset"], doc["inverse"], doc["temp_c"])
                            navlink.upload_accel_cal(ser, *sent)
                            cal.upload, cal.upload_packets = "sending", 0
                        elif cal.upload == "sending":
                            cal.upload_packets += 1
                            if navlink.accel_cal_matches(pkt, sent[0], sent[1]):
                                cal.upload = "ok"
                                print("calibration stored on the MCU", file=sys.stderr)
                            elif cal.upload_packets > UPLOAD_CONFIRM_PACKETS:
                                cal.upload = "failed"
                                print("MCU did not report the uploaded calibration", file=sys.stderr)
        except (serial.SerialException, RuntimeError) as e:
            state["error"] = str(e)
            print(f"\n[Serial] {e}", file=sys.stderr)

    threading.Thread(target=worker, daemon=True).start()

    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "text.color": TEXT,
        "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "font.family": "DejaVu Sans",
    })
    fig = plt.figure(figsize=(16, 9))
    fig.canvas.manager.set_window_title("Akselerometro kalibracija")
    gs = fig.add_gridspec(3, 6, height_ratios=[1, 1, 0.62], hspace=0.25, wspace=0.18,
                          left=0.02, right=0.98, top=0.9, bottom=0.03)
    fig.text(0.02, 0.95, "Akselerometro kalibracija · 6 padėtys", fontsize=20, fontweight="bold")
    fig.text(0.98, 0.95, "'r' iš naujo   'q' išeiti", fontsize=11, color=MUTED, ha="right")

    # --- 3D: live vector and the 6 targets ---
    ax3 = fig.add_subplot(gs[0:2, 0:3], projection="3d")
    ax3.set_facecolor(BG)
    for pane in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        pane.set_pane_color((0, 0, 0, 0))
        pane._axinfo["grid"]["color"] = EDGE
    lim = 1.35
    ax3.set_xlim(-lim, lim), ax3.set_ylim(-lim, lim), ax3.set_zlim(-lim, lim)
    ax3.set_box_aspect([1, 1, 1])
    ax3.set_xlabel("X (g)"), ax3.set_ylabel("Y (g)"), ax3.set_zlabel("Z (g)")
    u, v = np.mgrid[0 : 2 * np.pi : 36j, 0 : np.pi : 18j]
    ax3.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color=EDGE, linewidth=0.5)
    for i in range(3):
        e = np.zeros(3)
        e[i] = lim
        ax3.plot(*np.array([-e, e]).T, color=EDGE, linewidth=1)
    targets, rings = {}, {}
    for s in SIDES:
        i, sign = SIDE_AXIS[s]
        pos = np.zeros(3)
        pos[i] = sign
        (targets[s],) = ax3.plot(*pos[:, None], marker="o", markersize=15, color=PENDING, linestyle="")
        (rings[s],) = ax3.plot(*pos[:, None], marker="o", markersize=26, markerfacecolor="none",
                               markeredgewidth=2.5, color=ACTIVE, linestyle="", alpha=0)
        ax3.text(*(pos * 1.25), s, color=TEXT, fontsize=12, fontweight="bold", ha="center", va="center")
    (vec_line,) = ax3.plot([0, 0], [0, 0], [0, 1], color=VECTOR, linewidth=4)
    (vec_tip,) = ax3.plot([0], [0], [1], marker="o", markersize=9, color=VECTOR)
    ax3.plot([0], [0], [0], marker="o", markersize=4, color=MUTED)

    # --- side cards: +X +Y +Z on top, -X -Y -Z below ---
    cards = {}
    for k, s in enumerate(("+X", "+Y", "+Z", "-X", "-Y", "-Z")):
        ax = fig.add_subplot(gs[k // 3, 3 + k % 3])
        ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.axis("off")
        box = FancyBboxPatch((0.03, 0.04), 0.94, 0.92, boxstyle="round,pad=0,rounding_size=0.06",
                             facecolor=PANEL, edgecolor=EDGE, linewidth=2)
        ax.add_patch(box)
        title = ax.text(0.5, 0.72, s, fontsize=34, fontweight="bold", ha="center", va="center", color=PENDING)
        sub = ax.text(0.5, 0.5, f"{s} aukštyn", fontsize=11, ha="center", va="center", color=MUTED)
        ax.add_patch(Rectangle((0.12, 0.27), 0.76, 0.06, facecolor=EDGE, edgecolor="none"))
        bar = ax.add_patch(Rectangle((0.12, 0.27), 0.0, 0.06, facecolor=ACTIVE, edgecolor="none"))
        info = ax.text(0.5, 0.14, "laukia", fontsize=10, ha="center", va="center", color=MUTED)
        cards[s] = (box, title, sub, bar, info)

    # --- banner ---
    axb = fig.add_subplot(gs[2, :])
    axb.set_xlim(0, 1), axb.set_ylim(0, 1), axb.axis("off")
    axb.add_patch(FancyBboxPatch((0.003, 0.05), 0.994, 0.9, boxstyle="round,pad=0,rounding_size=0.04",
                                 facecolor=PANEL, edgecolor=EDGE, linewidth=2))
    headline = axb.text(0.025, 0.68, "", fontsize=20, fontweight="bold", va="center")
    hint = axb.text(0.025, 0.32, "", fontsize=12, color=MUTED, va="center")

    meter_artists = []  # hidden once the calibration is done
    meters = {}
    for row, (key, label, limit) in enumerate((("acc", "judėjimas: akselerometras", ACCEL_STD_MAX_G),
                                               ("gyro", "judėjimas: giroskopas", GYRO_STD_MAX_DPS))):
        y = 0.66 - row * 0.3
        meter_artists.append(axb.text(0.62, y, label, fontsize=10, color=MUTED, va="center"))
        meter_artists.append(axb.add_patch(Rectangle((0.76, y - 0.06), 0.12, 0.12, facecolor=EDGE, edgecolor="none")))
        fill = axb.add_patch(Rectangle((0.76, y - 0.06), 0.0, 0.12, facecolor=DONE, edgecolor="none"))
        meter_artists.append(fill)
        meter_artists += axb.plot([0.76 + 0.12 * 0.5] * 2, [y - 0.09, y + 0.09], color=TEXT, linewidth=1)  # the limit
        meters[key] = (fill, limit)
    overall = axb.text(0.975, 0.5, "0/6", fontsize=30, fontweight="bold", ha="right", va="center")

    def update(_):
        with lock:
            acc = cal.acc_now.copy()
            up, tilt, still = cal.up, cal.tilt_deg, cal.still
            noise = {"acc": cal.acc_noise, "gyro": cal.gyro_noise}
            prog = {s: cal.progress(s) for s in SIDES}
            done = {s: cal.done(s) for s in SIDES}
            n_done = cal.n_done
            result, saved_to, err = cal.result, cal.saved_to, state["error"]
            upload = cal.upload
            sides = cal.sides

        # 3D
        vec_line.set_data([0, acc[0]], [0, acc[1]])
        vec_line.set_3d_properties([0, acc[2]])
        vec_tip.set_data([acc[0]], [acc[1]])
        vec_tip.set_3d_properties([acc[2]])
        for s in SIDES:
            collecting = s == up and still and not done[s]
            targets[s].set_color(DONE if done[s] else ACTIVE if collecting else PENDING)
            rings[s].set_alpha(1.0 if s == up and result is None else 0.0)
            rings[s].set_color(DONE if done[s] else ACTIVE if still else WARN)

        # cards
        for s, (box, title, sub, bar, info) in cards.items():
            bar.set_width(0.76 * prog[s])
            if done[s]:
                box.set_edgecolor(DONE)
                title.set_color(DONE)
                bar.set_facecolor(DONE)
                if result is not None:
                    v = result["sides"][s]
                    info.set_text(f"|a| = {v['calibrated_norm_g']:.4f} g  ·  triukšmas {v['raw_std_mg'].max():.1f} mg")
                else:
                    info.set_text(f"atlikta  ·  |a| žalias {np.linalg.norm(sides[s].mean):.3f} g")
                info.set_color(TEXT)
            elif s == up:
                box.set_edgecolor(ACTIVE if still else WARN)
                title.set_color(ACTIVE if still else WARN)
                bar.set_facecolor(ACTIVE)
                info.set_text(f"renkama {100 * prog[s]:.0f} %" if still else "laikyk ramiai…")
                info.set_color(ACTIVE if still else WARN)
            else:
                box.set_edgecolor(EDGE)
                title.set_color(PENDING if prog[s] == 0 else ACTIVE)
                info.set_text("laukia" if prog[s] == 0 else f"pristabdyta {100 * prog[s]:.0f} %")
                info.set_color(MUTED)

        # banner
        remaining = [s for s in SIDES if not done[s]]
        if err:
            headline.set_text("Ryšio klaida"), headline.set_color(WARN)
            hint.set_text(err)
        elif result is not None:
            q = result
            worst = max(q["non_ortho"].values())
            mcu = {"sending": "siunčiama į MCU…", "ok": "įrašyta į MCU", "failed": "⚠ MCU neįrašė"}.get(upload, "")
            headline.set_text("  ·  ".join(x for x in ("Kalibracija baigta", saved_to and saved_to.name, mcu) if x))
            headline.set_color(WARN if upload == "failed" else DONE)
            off = ", ".join(f"{c} {1000 * o:+.0f}" for c, o in zip("XYZ", q["offset"]))
            sc = ", ".join(f"{c} {k:.4f}" for c, k in zip("XYZ", q["scale"]))
            warn = f"  ·  ⚠ pusės laikytos kreivai? ({worst:.1f}° > {NON_ORTHO_WARN_DEG:.0f}°)" if worst > NON_ORTHO_WARN_DEG else ""
            hint.set_text(f"poslinkis [mg]: {off}   ·   mastelis: {sc}\n"
                          f"neortogonalumas ≤ {worst:.2f}°   ·   |a| paklaida ≤ {q['max_norm_error_mg']:.1f} mg{warn}")
        elif up is None:
            headline.set_text("Pastatyk plokštę viena puse tiesiai aukštyn"), headline.set_color(TEXT)
            hint.set_text(f"liko: {'  '.join(remaining)}   ·   arčiausia ašis per {tilt:.0f}° nuo vertikalės" if tilt else "")
        elif done[up]:
            headline.set_text(f"{up} jau atlikta: apversk kita puse"), headline.set_color(DONE)
            hint.set_text(f"liko: {'  '.join(remaining)}")
        elif not still:
            headline.set_text(f"{up} aukštyn: laikyk ramiai"), headline.set_color(WARN)
            hint.set_text("padėk ant stalo ir nejudink · X ir Y pusėms atremk į ką nors stačiakampio (dėžę)")
        else:
            headline.set_text(f"Renkama {up}: {100 * prog[up]:.0f} %"), headline.set_color(ACTIVE)
            hint.set_text(f"nejudink dar {HOLD_S * (1 - prog[up]):.1f} s   ·   liko: {'  '.join(remaining)}")

        for key, (fill, limit) in meters.items():
            frac = min(noise[key] / limit, 2.0) / 2.0  # the limit sits in the middle
            fill.set_width(0.12 * frac)
            fill.set_facecolor(DONE if noise[key] <= limit else WARN)
        for a in meter_artists:
            a.set_visible(result is None)
        overall.set_text(f"{n_done}/6")
        overall.set_color(DONE if n_done == 6 else TEXT)
        return []

    def on_key(event):
        if event.key in ("q", "escape"):
            plt.close("all")
        elif event.key == "r":
            with lock:
                cal.reset()

    fig.canvas.mpl_connect("key_press_event", on_key)
    ani = animation.FuncAnimation(fig, update, interval=50, cache_frame_data=False)  # noqa: F841
    try:
        plt.show()
    finally:
        state["running"] = False


if __name__ == "__main__":
    main()
