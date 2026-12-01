"""Live map of the room from the ToF sensor on the tripod, placed with the orientation from the
gyro + accelerometer + magnetometer (lib/tracker.py).

    python map_room.py                    # 's' save + pause, again: next scan; 'c' clear; 'q' quit
    python map_room.py --replay recordings/map_20261201_183000.navrec.gz

Screens, in order:
  1. hold still (2 s): gyro bias and starting tilt; raw sensor data shown
  2. pan and tilt the tripod until the magnetometer's axes are found: move the dot into the ring
     (planned for the fastest progress)
  3. the map: the view from the device (turns with it), a 360 deg panorama of what is measured
     (gray = never seen: point there) and the floor plan from above
  4. paused (after 's', to move the tripod): only where the device points

Scans: 's' saves the points to scans/scan_<launch time>_<nr>.ply and pauses (no new points, the
orientation keeps tracking; the screen shows only where the device points): move the tripod,
then 's' again starts the next scan from an empty map. No calibration again, and all scans
share the same yaw 0, so they line up in rotation; the tripod's move itself (a shift) has to be
found by matching them later.

Every run is recorded (all raw packets, gzip) to recordings/map_<launch time>.navrec.gz, for
replaying with --replay.
"""

import argparse
import datetime
import pathlib
import time

import matplotlib.animation as animation
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 - registers 3D projection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from lib import mag_alignment, navlink, room_map, tof
from lib.tracker import LiveTracker

RECORDINGS = pathlib.Path(__file__).resolve().parent / "recordings"
SCANS = pathlib.Path(__file__).resolve().parent / "scans"
MESSAGE_S = 6.0  # how long a "saved to ..." message stays

# --- look (light, as calibrate_accel.py) ---
BG = "#f6f7fa"
PANEL = "#ffffff"
EDGE = "#d5d9e2"
TEXT = "#1f2330"
MUTED = "#6b7285"
ACTIVE = "#d98a00"
DONE = "#1e9e57"
WARN = "#d64545"
AXIS_COLORS = ("#d64545", "#1e9e57", "#2f7fd8")  # X Y Z
DIST_CMAP = "viridis_r"  # near = yellow, far = dark
MAX_DIST_M = tof.MAX_RANGE_M

BOX = np.array([1.0, 0.6, 0.2])  # the device as a box, long along +X (where it looks)
VIEW_HALF = 1.2                  # first-person view: tan of the half-width (~50 deg)
VIEW_ASPECT = 0.62
VIEW_MARKER = 40                 # marker area: about one map bin seen from the middle, so surfaces look filled


def box_faces(R):
    """The box's 6 faces (world coordinates) for orientation R; the first one is the +X face."""
    hx, hy, hz = BOX / 2
    corners = np.array([[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)])
    c = corners @ R.T
    idx = [(4, 5, 7, 6), (0, 1, 3, 2), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    return [[c[i] for i in face] for face in idx]


def direction_text(d_yaw, d_pitch):
    """"↖ kairėn ir aukštyn" etc. for a move of (d_yaw, d_pitch) degrees; yaw + = left."""
    size = np.hypot(d_yaw, d_pitch)
    h = 0 if abs(d_yaw) < 0.35 * size else (1 if d_yaw > 0 else -1)    # 1 = left
    v = 0 if abs(d_pitch) < 0.35 * size else (1 if d_pitch > 0 else -1)  # 1 = up
    arrow = {(1, 0): "←", (-1, 0): "→", (0, 1): "↑", (0, -1): "↓",
             (1, 1): "↖", (-1, 1): "↗", (1, -1): "↙", (-1, -1): "↘"}[(h, v)]
    words = [w for w, on in (("kairėn", h == 1), ("dešinėn", h == -1), ("aukštyn", v == 1), ("žemyn", v == -1)) if on]
    return f"{arrow} {' ir '.join(words)}, į žiedą"


def az_el(v):
    """World directions (n, 3) -> (azimuth, elevation) in degrees; azimuth positive = left."""
    return (np.degrees(np.arctan2(v[:, 1], v[:, 0])),
            np.degrees(np.arctan2(v[:, 2], np.hypot(v[:, 0], v[:, 1]))))


def panel(ax):
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_color(EDGE)


def clean_3d(ax, lim):
    ax.set_facecolor(BG)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.set_pane_color((0, 0, 0, 0))
        pane._axinfo["grid"]["color"] = EDGE
    ax.set_xlim(-lim, lim), ax.set_ylim(-lim, lim), ax.set_zlim(-lim, lim)
    ax.set_box_aspect([1, 1, 1])


# ---------------------------------------------------------------------------------- pieces
class AutoRange:
    """Color limits that follow the data (2nd..98th percentile), smoothed so they don't jump."""

    def __init__(self, min_span, smooth=0.15):
        self.lo = self.hi = None
        self.min_span = min_span
        self.smooth = smooth

    def update(self, values):
        values = values[np.isfinite(values)]
        if len(values) < 3:
            return (0.0, 1.0) if self.lo is None else (self.lo, self.hi)
        lo, hi = np.percentile(values, [2, 98])
        if hi - lo < self.min_span:
            mid = (lo + hi) / 2
            lo, hi = mid - self.min_span / 2, mid + self.min_span / 2
        if self.lo is None:
            self.lo, self.hi = lo, hi
        else:
            self.lo += self.smooth * (lo - self.lo)
            self.hi += self.smooth * (hi - self.hi)
        return self.lo, self.hi


class TofGrids:
    """The latest raw ToF frame, one 8x8 grid per target (as show_raw_data.py)."""

    def __init__(self, fig, slots):
        cmap = plt.get_cmap(DIST_CMAP).copy()
        cmap.set_bad(EDGE)
        self.images = []
        for i, slot in enumerate(slots):
            ax = fig.add_subplot(slot)
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(f"ToF, {i + 1} taikinys [mm]", fontsize=10, color=MUTED)
            im = ax.imshow(np.full((8, 8), np.nan), cmap=cmap, vmin=0, vmax=MAX_DIST_M * 1000)
            self.images.append(im)
        fig.colorbar(self.images[-1], ax=[im.axes for im in self.images], fraction=0.05, pad=0.03)
        self.range = AutoRange(min_span=200.0)

    def update(self, pkt):
        zones = pkt.zones.astype(float)
        zones[zones < 0] = np.nan
        lo, hi = self.range.update(zones.ravel())
        for ch, im in enumerate(self.images):
            im.set_data(zones[:, ch].reshape(8, 8))
            im.set_clim(lo, hi)


class Status:
    """Bottom panel: a headline, a line under it, and an optional progress bar."""

    def __init__(self, fig, slot):
        ax = fig.add_subplot(slot)
        ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.003, 0.06), 0.994, 0.88, boxstyle="round,pad=0,rounding_size=0.04",
                                    facecolor=PANEL, edgecolor=EDGE, linewidth=2))
        self.headline = ax.text(0.02, 0.64, "", fontsize=17, fontweight="bold", va="center")
        self.line = ax.text(0.02, 0.28, "", fontsize=11, color=MUTED, va="center")
        self.bar_bg = ax.add_patch(Rectangle((0.72, 0.52), 0.25, 0.22, facecolor=EDGE, edgecolor="none"))
        self.bar = ax.add_patch(Rectangle((0.72, 0.52), 0.0, 0.22, facecolor=ACTIVE, edgecolor="none"))
        self.bar_text = ax.text(0.97, 0.28, "", fontsize=10, color=MUTED, va="center", ha="right")

    def set(self, headline, color, line="", progress=None, bar_text=""):
        self.headline.set_text(headline), self.headline.set_color(color)
        self.line.set_text(line)
        self.bar_bg.set_visible(progress is not None), self.bar.set_visible(progress is not None)
        if progress is not None:
            self.bar.set_width(0.25 * progress)
        self.bar_text.set_text(bar_text)


# ---------------------------------------------------------------------------------- screens
class StillScreen:
    """1. Hold still: the raw IMU and magnetometer data, ToF grids on the side."""

    def __init__(self, fig):
        gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.42], hspace=0.35, wspace=0.3,
                              left=0.03, right=0.97, top=0.9, bottom=0.03)
        self.ax_acc = fig.add_subplot(gs[0:2, 0], projection="3d")
        clean_3d(self.ax_acc, 1.2)
        self.acc_line = self.ax_acc.plot([0, 0], [0, 0], [0, 0], color=WARN, linewidth=3.5)[0]
        self.ax_gyro = fig.add_subplot(gs[0:2, 1])
        panel(self.ax_gyro)
        self.ax_gyro.axhline(0, color=MUTED, linewidth=0.8)
        self.bars = self.ax_gyro.bar(["X", "Y", "Z"], [0, 0, 0], color=AXIS_COLORS, width=0.5)
        self.ax_mag = fig.add_subplot(gs[0:2, 2], projection="3d")
        clean_3d(self.ax_mag, 100)
        self.mag_pts = self.ax_mag.plot([], [], [], ".", markersize=2, color=AXIS_COLORS[2])[0]
        self.tof = TofGrids(fig, [gs[0, 3], gs[1, 3]])
        self.status = Status(fig, gs[2, :])

    def update(self, s):
        pkt = s["pkt"]
        if pkt.n_imu:
            acc = (pkt.accel_g_cal if pkt.accel_g_cal is not None else pkt.accel_g)[-1]
            self.acc_line.set_data([0, acc[0]], [0, acc[1]]), self.acc_line.set_3d_properties([0, acc[2]])
            self.ax_acc.set_title(f"Akselerometras |a| = {np.linalg.norm(acc):.3f} g", fontsize=10)
            rates = pkt.gyro_dps.mean(axis=0)
            for bar, r in zip(self.bars, rates):
                bar.set_y(min(r, 0)), bar.set_height(abs(r))
            lim = max(3.0, 1.3 * np.abs(rates).max())
            self.ax_gyro.set_ylim(-lim, lim)
            self.ax_gyro.set_title("Giroskopas [°/s]: " + "  ".join(f"{r:+.2f}" for r in rates), fontsize=10)
        trail = s["mag_trail"]
        if len(trail):
            self.mag_pts.set_data(trail[:, 0], trail[:, 1]), self.mag_pts.set_3d_properties(trail[:, 2])
            self.ax_mag.set_title(f"Magnetometras |B| = {np.linalg.norm(trail[-1]):.0f} µT (be kalibracijos)",
                                  fontsize=10)
        self.tof.update(pkt)
        self.status.set(f"Laikyk ramiai: {100 * s['still_progress']:.0f} %", ACTIVE,
                        "giroskopo poslinkis ir pradinis polinkis; kryptis dabar = posūkis 0",
                        progress=s["still_progress"])


class AlignScreen:
    """2. Pan and tilt until the magnetometer's axes are found: the device, where to turn."""

    def __init__(self, fig):
        gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.42], hspace=0.35, wspace=0.3,
                              left=0.03, right=0.97, top=0.9, bottom=0.03)
        ax = fig.add_subplot(gs[0:2, 0:2], projection="3d")
        clean_3d(ax, 0.8)
        ax.set_xticklabels([]), ax.set_yticklabels([]), ax.set_zticklabels([])
        ax.plot([0, 0.8], [0, 0], [-0.8, -0.8], color=MUTED, linewidth=1.5)
        ax.text(0.85, 0, -0.8, "posūkis 0", color=MUTED, fontsize=9)
        self.box = Poly3DCollection(box_faces(np.eye(3)), facecolors=[ACTIVE] + ["#c9cedb"] * 5,
                                    edgecolors=TEXT, linewidths=0.8, alpha=0.9)
        ax.add_collection3d(self.box)
        ax.set_title("prietaisas (geltona = kur žiūri)", fontsize=10, color=MUTED)

        # where to turn: the motion so far as (yaw, pitch), left on screen = turning left
        self.ax_hint = fig.add_subplot(gs[0:2, 2])
        panel(self.ax_hint)
        self.ax_hint.grid(True, color=EDGE, linewidth=0.6)
        self.ax_hint.set_xlabel("posūkis [°]"), self.ax_hint.set_ylabel("polinkis [°]")
        self.track = self.ax_hint.plot([], [], ".", color="#9aa3b5", markersize=3)[0]
        self.now = self.ax_hint.plot([], [], "o", color=ACTIVE, markersize=12)[0]
        self.goal = self.ax_hint.plot([], [], "o", markersize=30, markerfacecolor="none",
                                      markeredgecolor=ACTIVE, markeredgewidth=3)[0]
        self.arrow = None
        self.tof = TofGrids(fig, [gs[0, 3], gs[1, 3]])
        self.status = Status(fig, gs[2, :])

    def update(self, s):
        self.box.set_verts(box_faces(s["R"]))
        yaw, pitch = s["align_now"]
        track = s.get("align_track")
        if track is not None and len(track):
            self.track.set_data(track[:, 0], track[:, 1])
        self.now.set_data([yaw], [pitch])
        lo_y = min(yaw, track[:, 0].min() if track is not None and len(track) else yaw)
        hi_y = max(yaw, track[:, 0].max() if track is not None and len(track) else yaw)
        mid = (lo_y + hi_y) / 2
        half = max(45.0, (hi_y - lo_y) / 2 + 20)
        self.ax_hint.set_xlim(mid + half, mid - half)  # inverted: positive yaw (left) on the left
        self.ax_hint.set_ylim(-70, 70)
        if self.arrow is not None:
            self.arrow.remove()
            self.arrow = None
        text = ""
        target = s.get("align_target")
        self.goal.set_data([], [])
        if target is not None:
            d_yaw = (target[0] - yaw + 180) % 360 - 180
            d_pitch = target[1] - pitch
            gx, gy = yaw + d_yaw, target[1]
            self.goal.set_data([gx], [gy])
            self.arrow = self.ax_hint.annotate("", xy=(gx, gy), xytext=(yaw, pitch),
                                               arrowprops=dict(arrowstyle="-|>", color=ACTIVE, lw=4,
                                                               mutation_scale=30, shrinkB=14))
            text = direction_text(d_yaw, d_pitch)
        self.ax_hint.set_title(text or "beveik: dar truputį pasukinėk", fontsize=16, fontweight="bold", color=ACTIVE)
        self.tof.update(s["pkt"])

        bar_text = ""
        if s["align_last_rms_deg"] is not None:
            bar_text = f"bandymas: paklaida {s['align_last_rms_deg']:.1f}° (reikia ≤ {mag_alignment.MAX_RMS_DEG:.0f}°)"
        self.status.set("Sukinėk stovą: posūkis ir polinkis", ACTIVE,
                        "ieškomos magnetometro ašys", progress=s["align_progress"], bar_text=bar_text)


class MapScreen:
    """3. The map: first-person view, panorama of what's measured, floor plan."""

    def __init__(self, fig):
        gs = fig.add_gridspec(2, 5, height_ratios=[1, 1], hspace=0.28, wspace=0.5,
                              left=0.03, right=0.97, top=0.9, bottom=0.06)
        # first person: perspective projection, x right, y up
        self.ax_view = fig.add_subplot(gs[:, 0:3])
        panel(self.ax_view)
        self.ax_view.set_xlim(-VIEW_HALF, VIEW_HALF)
        self.ax_view.set_ylim(-VIEW_HALF * VIEW_ASPECT * 1.3, VIEW_HALF * VIEW_ASPECT * 1.3)
        self.ax_view.set_aspect("equal")
        self.ax_view.set_xticks([]), self.ax_view.set_yticks([])
        self.view_pts = self.ax_view.scatter([], [], s=VIEW_MARKER, marker="s", c=[], cmap=DIST_CMAP, vmin=0,
                                             vmax=MAX_DIST_M, linewidths=0)
        self.horizon = self.ax_view.plot([], [], color=MUTED, linewidth=1, linestyle="--")[0]
        h = np.tan(np.radians(tof.FOV_DEG / 2))
        self.ax_view.plot([-h, h, h, -h, -h], [-h, -h, h, h, -h], color=ACTIVE, linewidth=1.5)
        self.ax_view.set_title("vaizdas iš prietaiso (geltonas kvadratas = ToF matymo laukas)",
                               fontsize=10, color=MUTED)
        fig.colorbar(self.view_pts, ax=self.ax_view, fraction=0.03, pad=0.01, label="m")

        # panorama: every direction around the tripod, gray = never measured
        self.ax_pano = fig.add_subplot(gs[0, 3:5])
        panel(self.ax_pano)
        cmap = plt.get_cmap(DIST_CMAP).copy()
        cmap.set_bad(EDGE)
        self.pano = self.ax_pano.imshow(np.full((room_map.N_EL, room_map.N_AZ), np.nan), cmap=cmap,
                                        vmin=0, vmax=MAX_DIST_M, origin="lower", aspect="auto",
                                        extent=[180, -180, -90, 90], interpolation="nearest")
        self.footprint = self.ax_pano.plot([], [], color=ACTIVE, linewidth=2)[0]
        self.ax_pano.set_xticks([180, 90, 0, -90, -180]), self.ax_pano.set_yticks([-90, -45, 0, 45, 90])
        self.ax_pano.set_xlabel("posūkis [°]"), self.ax_pano.set_ylabel("polinkis [°]")
        self.ax_pano.set_title("aprėptis (pilka = dar nematyta)", fontsize=10, color=MUTED)

        # floor plan: forward (yaw 0) up, left on the left
        self.ax_plan = fig.add_subplot(gs[1, 3:5])
        panel(self.ax_plan)
        self.ax_plan.set_aspect("equal")
        self.ax_plan.grid(True, color=EDGE, linewidth=0.6)
        self.plan_pts = self.ax_plan.scatter([], [], s=3, c=[], cmap="coolwarm", vmin=-1.5, vmax=1.5,
                                             linewidths=0)
        self.plan_fov = self.ax_plan.plot([], [], color=ACTIVE, linewidth=2)[0]
        self.ax_plan.plot([0], [0], "o", color=TEXT, markersize=5)
        self.ax_plan.set_title("planas iš viršaus [m] (spalva = aukštis)", fontsize=10, color=MUTED)
        fig.colorbar(self.plan_pts, ax=self.ax_plan, fraction=0.04, pad=0.02)
        self.plan_lim = 2.0
        self.info = fig.text(0.03, 0.02, "", fontsize=10, color=MUTED)
        self.view_range = AutoRange(min_span=0.3)
        self.pano_range = AutoRange(min_span=0.3)
        self.height_range = AutoRange(min_span=0.3)

    def update(self, s):
        R = s["R"]
        pts, _, pano = s["room"]
        # first person
        q = pts @ R  # device axes
        front = q[:, 0] > 0.05
        q = q[front]
        dist = np.linalg.norm(q, axis=1)
        order = np.argsort(-dist)  # far first, near drawn on top
        q, dist = q[order], dist[order]
        self.view_pts.set_offsets(np.column_stack([-q[:, 1] / q[:, 0], q[:, 2] / q[:, 0]]))
        self.view_pts.set_array(dist)
        self.view_pts.set_clim(*self.view_range.update(dist))
        az = np.radians(np.linspace(-180, 180, 361))
        hz = np.column_stack([np.cos(az), np.sin(az), np.zeros_like(az)]) @ R
        hz = hz[hz[:, 0] > 0.1]
        self.horizon.set_data(-hz[:, 1] / hz[:, 0], hz[:, 2] / hz[:, 0])

        # panorama + where the ToF looks now
        self.pano.set_data(pano[:, ::-1])
        self.pano.set_clim(*self.pano_range.update(pano.ravel()))
        t = np.tan(np.radians(tof.FOV_DEG / 2))
        edge = np.linspace(-t, t, 9)
        ring = np.concatenate([np.column_stack([np.ones(9), edge, np.full(9, t)]),
                               np.column_stack([np.ones(9), np.full(9, t), edge[::-1]]),
                               np.column_stack([np.ones(9), edge[::-1], np.full(9, -t)]),
                               np.column_stack([np.ones(9), np.full(9, -t), edge])])
        a, e = az_el(ring @ R.T)
        if a.max() - a.min() > 180:  # crosses the +-180 seam: don't draw a line across the panorama
            a = np.where(a < 0, a + 360, a)
        self.footprint.set_data(a, e)

        # floor plan
        self.plan_pts.set_offsets(np.column_stack([-pts[:, 1], pts[:, 0]]))
        self.plan_pts.set_array(pts[:, 2])
        self.plan_pts.set_clim(*self.height_range.update(pts[:, 2]))
        look = R[:, 0]
        yaw = np.arctan2(look[1], look[0])
        half = np.radians(tof.FOV_DEG / 2)
        r = 1.0
        wedge = [(-np.sin(yaw - half) * r, np.cos(yaw - half) * r), (0, 0), (-np.sin(yaw + half) * r, np.cos(yaw + half) * r)]
        self.plan_fov.set_data(*zip(*wedge))
        if len(pts):
            self.plan_lim = max(self.plan_lim, float(np.percentile(np.abs(pts[:, :2]), 99)) + 0.3)
        self.ax_plan.set_xlim(-self.plan_lim, self.plan_lim), self.ax_plan.set_ylim(-self.plan_lim, self.plan_lim)

        self.info.set_text(f"skenavimas {s['scan']}  ·  taškų {len(pts)}  ·  ToF kadrų {s['map_frames']}"
                           + (f"  ·  {s['message']}" if s.get("message") else ""))


class PausedScreen:
    """Scanning paused to move the tripod: only where the device points, as an arrow."""

    def __init__(self, fig):
        gs = fig.add_gridspec(2, 1, height_ratios=[1.6, 0.42], hspace=0.2,
                              left=0.03, right=0.97, top=0.9, bottom=0.03)
        ax = fig.add_subplot(gs[0], projection="3d")
        clean_3d(ax, 1.0)
        ax.set_xticklabels([]), ax.set_yticklabels([]), ax.set_zticklabels([])
        a = np.linspace(0, 2 * np.pi, 73)
        ax.plot(np.cos(a), np.sin(a), np.zeros_like(a), color=EDGE, linewidth=1)  # level circle
        ax.plot([0, 1.1], [0, 0], [0, 0], color=MUTED, linewidth=1.5)
        ax.text(1.15, 0, 0, "posūkis 0", color=MUTED, fontsize=10)
        self.arrow = ax.plot([0, 1], [0, 0], [0, 0], color=ACTIVE, linewidth=5)[0]
        self.tip = ax.plot([1], [0], [0], "o", color=ACTIVE, markersize=12)[0]
        self.shadow = ax.plot([0, 1], [0, 0], [0, 0], color=ACTIVE, linewidth=1.5, linestyle=":")[0]
        self.status = Status(fig, gs[1])

    def update(self, s):
        look = s["R"][:, 0]
        self.arrow.set_data([0, look[0]], [0, look[1]]), self.arrow.set_3d_properties([0, look[2]])
        self.tip.set_data([look[0]], [look[1]]), self.tip.set_3d_properties([look[2]])
        self.shadow.set_data([0, look[0]], [0, look[1]]), self.shadow.set_3d_properties([0, 0])
        line = "'s': naujas skenavimas (posūkis 0 tas pats)"
        if s.get("message"):
            line = f"{s['message']}   ·   {line}"
        self.status.set(f"Pauzė: perkelk stovą (skenavimas {s['scan']} baigtas)", ACTIVE, line)


# ---------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--port", default=navlink.PORT)
    p.add_argument("--replay", help="įrašas (.navrec.gz) vietoj gyvo ryšio")
    args = p.parse_args()

    stamp = f"{datetime.datetime.now():%Y%m%d_%H%M%S}"  # this run: the recording and every scan carry it
    record = None
    if not args.replay:
        record = RECORDINGS / f"map_{stamp}.navrec.gz"
        print(f"įrašoma į {record}")
    live = LiveTracker(args.port, replay=args.replay, record=record)

    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "text.color": TEXT,
        "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": EDGE, "font.family": "DejaVu Sans",
        # this window's keys, not matplotlib's (save figure, back)
        "keymap.save": [], "keymap.back": ["left", "backspace"],
    })
    fig = plt.figure(figsize=(16, 9))
    fig.canvas.manager.set_window_title("Kambario žemėlapis")
    screen = {"kind": None, "obj": None}
    message = {"text": "", "until": 0.0}
    titles = {"wait": "Kambario žemėlapis", "still": "1/3 · Laikyk ramiai",
              "align": "2/3 · Magnetometro ašys", "map": "Kambario žemėlapis",
              "paused": "Pauzė"}

    def show(kind):
        fig.clf()
        fig.text(0.03, 0.95, titles[kind], fontsize=20, fontweight="bold")
        fig.text(0.97, 0.95, "'s' išsaugoti ir pauzė / naujas skenavimas   'c' išvalyti   'q' išeiti",
                 fontsize=11, color=MUTED, ha="right")
        screen["kind"] = kind
        screen["obj"] = {"still": StillScreen, "align": AlignScreen, "map": MapScreen,
                         "paused": PausedScreen}.get(kind, lambda f: None)(fig)
        if kind == "wait":
            screen["msg"] = fig.text(0.5, 0.5, "", fontsize=16, ha="center", color=MUTED)

    def update(_):
        s = live.snapshot(room=screen["kind"] == "map")
        s["message"] = message["text"] if time.monotonic() < message["until"] else ""
        if s["error"] or s["pkt"] is None:
            if screen["kind"] != "wait":
                show("wait")
            screen["msg"].set_text(s["error"] or "Laukiama duomenų…")
            screen["msg"].set_color(WARN if s["error"] else MUTED)
            return []
        kind = ("still" if not s["started"] else "align" if not s["ready"]
                else "paused" if s["paused"] else "map")
        if kind != screen["kind"]:
            show(kind)
            if kind == "map":
                return []  # the map's data comes with the next snapshot
        screen["obj"].update(s)
        return []

    def on_key(event):
        if event.key in ("q", "escape"):
            plt.close("all")
        elif event.key == "c":
            live.clear_map()
        elif event.key == "s":
            was_paused = live.snapshot()["paused"]
            path = live.save_or_next(SCANS, f"scan_{stamp}")
            if not was_paused:
                say(f"išsaugota {path.name}" if path else "nėra taškų, neišsaugota")

    def say(text):
        print(text)
        message.update(text=text, until=time.monotonic() + MESSAGE_S)

    fig.canvas.mpl_connect("key_press_event", on_key)
    ani = animation.FuncAnimation(fig, update, interval=80, cache_frame_data=False)  # noqa: F841
    try:
        plt.show()
    finally:
        live.stop()


if __name__ == "__main__":
    main()
