"""Live orientation of the device: gyro + accelerometer + magnetometer through lib/tracker.py.

    python show_pose.py        # 'z' = yaw 0 here, 'a' = redo the magnetometer alignment, 'q' = quit
    python show_pose.py --no-mag   # yaw from the gyro alone, to compare

At the start hold it still for 2 s (gyro bias, pitch/roll; yaw starts at 0). Then pan and tilt
it so the magnetometer's mounting can be found (last run's is checked first); until then yaw is
from the gyro alone.
"""

import argparse

import matplotlib.animation as animation
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 - registers 3D projection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from lib import mag_alignment, navlink
from lib.tracker import LiveTracker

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
ANGLE_COLORS = ("#d98a00", "#2f7fd8", "#9b4fd1")  # yaw pitch roll

# the device drawn as a box, body axes: long along +X (where it looks)
BOX = np.array([1.0, 0.6, 0.2])
ALIGN_LT = {
    "none": ("nežinomas", ACTIVE),
    "stored": ("tikrinamas praėjusio karto", ACTIVE),
    "confirmed": ("patvirtintas", DONE),
    "fitted": ("nustatytas iš naujo", DONE),
}


def box_faces(R):
    """The box's 6 faces (world coordinates) for orientation R; the first one is the +X face."""
    hx, hy, hz = BOX / 2
    corners = np.array([[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)])
    c = corners @ R.T
    idx = [(4, 5, 7, 6), (0, 1, 3, 2), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    return [[c[i] for i in face] for face in idx]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--port", default=navlink.PORT)
    p.add_argument("--no-mag", action="store_true", help="posūkis tik iš giroskopo (palyginimui)")
    args = p.parse_args()
    live = LiveTracker(args.port, use_mag=not args.no_mag)

    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "text.color": TEXT,
        "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": EDGE, "font.family": "DejaVu Sans",
    })
    fig = plt.figure(figsize=(16, 9))
    fig.canvas.manager.set_window_title("Orientacija")
    gs = fig.add_gridspec(3, 6, height_ratios=[0.55, 1.15, 0.62], hspace=0.32, wspace=0.25,
                          left=0.02, right=0.98, top=0.9, bottom=0.03)
    fig.text(0.02, 0.95, "Orientacija · giroskopas + akselerometras + magnetometras", fontsize=20, fontweight="bold")
    fig.text(0.98, 0.95, "'z' posūkis = 0 čia   'a' magnetometro ašys iš naujo   'q' išeiti",
             fontsize=11, color=MUTED, ha="right")

    # --- 3D device ---
    ax3 = fig.add_subplot(gs[0:2, 0:3], projection="3d")
    ax3.set_facecolor(BG)
    for pane in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        pane.set_pane_color((0, 0, 0, 0))
        pane._axinfo["grid"]["color"] = EDGE
    lim = 0.8
    ax3.set_xlim(-lim, lim), ax3.set_ylim(-lim, lim), ax3.set_zlim(-lim, lim)
    ax3.set_box_aspect([1, 1, 1])
    ax3.set_xticklabels([]), ax3.set_yticklabels([]), ax3.set_zticklabels([])
    grid = np.linspace(-lim, lim, 9)
    for g in grid:  # floor
        ax3.plot([g, g], [-lim, lim], [-lim, -lim], color=EDGE, linewidth=0.6)
        ax3.plot([-lim, lim], [g, g], [-lim, -lim], color=EDGE, linewidth=0.6)
    ax3.plot([0, lim], [0, 0], [-lim, -lim], color=MUTED, linewidth=1.5)
    ax3.text(lim * 1.05, 0, -lim, "posūkis 0", color=MUTED, fontsize=9)
    face_colors = [ACTIVE] + ["#c9cedb"] * 5
    box = Poly3DCollection(box_faces(np.eye(3)), facecolors=face_colors, edgecolors=TEXT, linewidths=0.8, alpha=0.9)
    ax3.add_collection3d(box)
    axis_lines = [ax3.plot([0, 0], [0, 0], [0, 0], color=c, linewidth=3)[0] for c in AXIS_COLORS]
    axis_labels = [ax3.text(0, 0, 0, n, color=c, fontsize=12, fontweight="bold") for n, c in zip("XYZ", AXIS_COLORS)]
    ax3.set_title("+X (geltona) = kur žiūri prietaisas", color=MUTED, fontsize=10)

    # --- angle cards ---
    cards = []
    for k, (name, color) in enumerate(zip(("Posūkis (yaw)", "Polinkis (pitch)", "Pasvirimas (roll)"), ANGLE_COLORS)):
        ax = fig.add_subplot(gs[0, 3 + k])
        ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.03, 0.05), 0.94, 0.9, boxstyle="round,pad=0,rounding_size=0.08",
                                    facecolor=PANEL, edgecolor=color, linewidth=2))
        ax.text(0.5, 0.78, name, fontsize=11, ha="center", va="center", color=MUTED)
        value = ax.text(0.5, 0.42, "--", fontsize=30, fontweight="bold", ha="center", va="center", color=color)
        sigma = ax.text(0.5, 0.15, "", fontsize=10, ha="center", va="center", color=MUTED)
        cards.append((value, sigma))

    # --- history plot ---
    axh = fig.add_subplot(gs[1, 3:6])
    axh.set_facecolor(PANEL)
    axh.grid(True, color=EDGE, linewidth=0.6)
    axh.set_ylabel("°")
    axh.set_xlabel("s")
    hist_lines = [axh.plot([], [], color=c, linewidth=1.6, label=n)[0]
                  for c, n in zip(ANGLE_COLORS, ("posūkis", "polinkis", "pasvirimas"))]
    axh.legend(loc="upper left", facecolor=PANEL, edgecolor=EDGE, labelcolor=TEXT, fontsize=9)

    # --- status panel ---
    axb = fig.add_subplot(gs[2, :])
    axb.set_xlim(0, 1), axb.set_ylim(0, 1), axb.axis("off")
    axb.add_patch(FancyBboxPatch((0.003, 0.05), 0.994, 0.9, boxstyle="round,pad=0,rounding_size=0.04",
                                 facecolor=PANEL, edgecolor=EDGE, linewidth=2))
    headline = axb.text(0.02, 0.7, "", fontsize=18, fontweight="bold", va="center")
    line1 = axb.text(0.02, 0.38, "", fontsize=11, color=MUTED, va="center")
    line2 = axb.text(0.02, 0.17, "", fontsize=10, color=MUTED, va="center")
    align_label = axb.text(0.70, 0.7, "magnetometro ašys", fontsize=10, color=MUTED, va="center")
    align_bg = axb.add_patch(Rectangle((0.82, 0.64), 0.15, 0.12, facecolor=EDGE, edgecolor="none"))
    align_bar = axb.add_patch(Rectangle((0.82, 0.64), 0.0, 0.12, facecolor=ACTIVE, edgecolor="none"))
    align_text = axb.text(0.70, 0.42, "", fontsize=10, va="center")

    def update(_):
        s = live.snapshot()
        pkt = s.get("pkt")

        if s["error"]:
            headline.set_text("Ryšio klaida"), headline.set_color(WARN)
            line1.set_text(s["error"])
            return []
        if pkt is None:
            headline.set_text("Laukiama duomenų…"), headline.set_color(MUTED)
            return []

        # status
        if not s["started"]:
            headline.set_text(f"Laikyk ramiai: {100 * s['still_progress']:.0f} %"), headline.set_color(ACTIVE)
            line1.set_text("2 s ramybės: giroskopo poslinkis ir pradinis polinkis, posūkis prasideda nuo 0")
        else:
            headline.set_text("")
            bias = ", ".join(f"{v:+.2f}" for v in s["bias_dps"])
            still = "   ·   ramybė: giroskopas kalibruojamas" if s["still"] else ""
            line1.set_text(f"giroskopo poslinkis [°/s]: {bias}{still}")
        line2.set_text("" if s["accel_calibrated"] else "⚠ akselerometras nekalibruotas (calibrate_accel.py)")
        line2.set_color(WARN)

        # alignment
        text, color = ALIGN_LT[s["align_status"]]
        done = s["align_status"] in ("confirmed", "fitted")
        for item in (align_label, align_bg, align_bar, align_text):  # only shown while collecting
            item.set_visible(not done)
        if done:
            extra = ""
        else:
            align_bar.set_width(0.15 * s["align_progress"])
            extra = "  ·  pasuk stovą: posūkis ir polinkis"
            if s["align_last_rms_deg"] is not None:
                extra += (f"\n     bandymas: paklaida {s['align_last_rms_deg']:.1f}° (reikia ≤ {mag_alignment.MAX_RMS_DEG:.0f}°)")
        align_bar.set_facecolor(color)
        align_text.set_text(text + extra), align_text.set_color(color)

        if not s["started"]:
            return []

        # device
        R = s["R"]
        box.set_verts(box_faces(R))
        for i, (line, label) in enumerate(zip(axis_lines, axis_labels)):
            tip = R[:, i] * 0.75
            line.set_data([0, tip[0]], [0, tip[1]])
            line.set_3d_properties([0, tip[2]])
            label.set_position((tip[0] * 1.1, tip[1] * 1.1))
            label.set_3d_properties(tip[2] * 1.1, "z")

        # angles: yaw's uncertainty is about world z, pitch/roll's about the horizontal axes
        sig = s["sigma_deg"]
        for (value, sigma), angle, sd in zip(cards, s["ypr"], (sig[2], max(sig[0], sig[1]), max(sig[0], sig[1]))):
            value.set_text(f"{angle:+.1f}°")
            sigma.set_text(f"± {sd:.2f}°")

        hist = np.array(s["history"]) if s["history"] else None
        if hist is not None and len(hist) > 1:
            t = hist[:, 0] - hist[-1, 0]
            for k, line in enumerate(hist_lines):
                line.set_data(t, hist[:, 1 + k])
            axh.set_xlim(-60, 0)
            lo, hi = hist[:, 1:].min(), hist[:, 1:].max()
            pad = max(5.0, 0.1 * (hi - lo))
            axh.set_ylim(lo - pad, hi + pad)
        return []

    def on_key(event):
        if event.key in ("q", "escape"):
            plt.close("all")
        elif event.key == "z":
            live.zero_yaw()
        elif event.key == "a":
            live.redo_alignment()

    fig.canvas.mpl_connect("key_press_event", on_key)
    ani = animation.FuncAnimation(fig, update, interval=50, cache_frame_data=False)  # noqa: F841
    try:
        plt.show()
    finally:
        live.stop()


if __name__ == "__main__":
    main()
