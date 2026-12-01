"""Live view of the raw sensor data: ToF heatmaps, accel vector, gyro bars, magnetometer.

    python show_raw_data.py      # 'q' = quit, 's' = save the magnetometer calibration to the MCU's EEPROM

The magnetometer panel shows the last MAG_TRAIL raw samples: turned in all directions they
form a sphere, whose center is the board's own offset the MCU calibrates out.
"""

import collections
import sys
import threading
import time

import matplotlib.animation as animation
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 - registers 3D projection
import numpy as np
import serial

from lib import navlink

MAX_CAP = 5000.0
MAG_TRAIL = 600  # samples, 12 s at 50 Hz
MAG_LIM_UT = 100.0

MAG_STATUS_LT = {0: "nekalibruotas", 1: "įkeltas iš EEPROM (netikrintas)", 2: "patvirtintas", 3: "įtartinas"}

# --- Shared State ---
data_lock = threading.Lock()
running = True
save_requested = False  # 's' pressed, the serial thread sends it

latest_zones = None
latest_accel = (0.0, 0.0, 1.0)        # (ax, ay, az) in g
latest_gyro_rates = (0.0, 0.0, 0.0)   # (gx, gy, gz) in deg/s, raw (bias not removed)
latest_temp = None                    # MPU die temperature in °C
latest_pkt = None                     # last packet, for counters and the magnetometer calibration
mag_trail = collections.deque(maxlen=MAG_TRAIL)  # raw magnetometer samples in µT


def serial_worker():
    """Background thread: keeps the latest packet values for the plot."""
    global latest_zones, latest_accel, latest_gyro_rates, latest_temp, latest_pkt, save_requested

    try:
        with navlink.open_port() as ser:
            for pkt in navlink.read_packets(ser):
                if not running:
                    break
                with data_lock:
                    latest_zones = pkt.zones
                    latest_pkt = pkt
                    if pkt.n_imu > 0:
                        acc = pkt.accel_g_cal if pkt.accel_g_cal is not None else pkt.accel_g
                        latest_accel = tuple(float(v) for v in acc[-1])
                        latest_gyro_rates = tuple(float(v) for v in pkt.gyro_dps[-1])
                        # average the batch: one sample's temp is only ~0.003 °C/LSB but noisy
                        latest_temp = float(pkt.temp_c.mean())
                    mag_trail.extend(pkt.mag_ut)
                    send_save = save_requested
                    save_requested = False
                if send_save:
                    navlink.request_mag_cal_save(ser)
                    print("magnetometro kalibracijos išsaugojimo užklausa išsiųsta", file=sys.stderr)

    except serial.SerialException as e:
        print(f"\n[Serial Error] {e}", file=sys.stderr)
    except Exception as e:
        print(f"\n[Worker Error] {e}", file=sys.stderr)


def on_key(event):
    global save_requested
    if event.key in ("q", "escape"):
        plt.close("all")
    elif event.key == "s":
        with data_lock:
            save_requested = True


def main():
    global running

    # Start serial background thread
    t = threading.Thread(target=serial_worker, daemon=True)
    t.start()

    # Wait briefly for first packet
    for _ in range(50):
        with data_lock:
            if latest_zones is not None:
                break
        time.sleep(0.02)

    # Setup layout: 2 rows (Row 0: one ToF heatmap per target, Row 1: Accel 3D + Gyro bars + Mag 3D)
    fig = plt.figure(figsize=(18, 9))
    fig.canvas.mpl_connect("key_press_event", on_key)

    gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 1.3], hspace=0.35, wspace=0.4)

    # --- Top Row: ToF Heatmaps, 3 grid columns each ---
    axes_tof = [fig.add_subplot(gs[0, 3 * i : 3 * i + 3]) for i in range(navlink.N_TARGETS)]
    cmap = plt.get_cmap("viridis_r").copy()
    cmap.set_bad(color="gray")

    dummy_grid = np.ma.masked_less(np.zeros((8, 8)), 0)
    images = []
    cbars = []

    for i, ax in enumerate(axes_tof):
        im = ax.imshow(dummy_grid, cmap=cmap, interpolation="nearest", vmin=0, vmax=MAX_CAP)
        ax.set_title(f"Kanalas {i}")
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        images.append(im)
        cbars.append(cbar)

    # --- Bottom Left: 3D Accelerometer Vector ---
    ax_acc = fig.add_subplot(gs[1, 0:2], projection="3d")
    ax_acc.set_xlim([-1.5, 1.5])
    ax_acc.set_ylim([-1.5, 1.5])
    ax_acc.set_zlim([-1.5, 1.5])
    ax_acc.set_xlabel("X (g)")
    ax_acc.set_ylabel("Y (g)")
    ax_acc.set_zlabel("Z (g)")
    ax_acc.set_box_aspect([1, 1, 1])

    (acc_line,) = ax_acc.plot([0, 0], [0, 0], [0, 0], color="#e74c3c", linewidth=3.5)
    (acc_tip,) = ax_acc.plot([0], [0], [0], marker="o", markersize=8, color="#c0392b")
    (acc_proj,) = ax_acc.plot([0, 0], [0, 0], [0, 0], color="gray", linestyle=":", linewidth=1.2)
    ax_acc.plot([0], [0], [0], marker="o", markersize=4, color="black")

    # --- Bottom Middle: Gyroscope Bidirectional Bar Chart ---
    ax_gyro = fig.add_subplot(gs[1, 2:4])
    ax_gyro.set_ylabel("Kampinis greitis (°/s), su poslinkiu")
    ax_gyro.set_ylim(-550, 550)
    ax_gyro.set_yticks([-500, -250, 0, 250, 500])
    ax_gyro.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.7)
    ax_gyro.grid(True, linestyle=":", alpha=0.5)

    axis_names = ["X", "Y", "Z"]
    bar_colors = ["#e74c3c", "#2ecc71", "#3498db"]
    bars = ax_gyro.bar(axis_names, [0.0, 0.0, 0.0], color=bar_colors, width=0.45)

    bar_texts = [
        ax_gyro.text(i, 20, "0.0 °/s", ha="center", va="bottom", fontsize=10, fontweight="bold")
        for i in range(3)
    ]

    # --- Bottom Right: Magnetometer raw samples + calibration sphere ---
    ax_mag = fig.add_subplot(gs[1, 4:6], projection="3d")
    ax_mag.set_xlim([-MAG_LIM_UT, MAG_LIM_UT])
    ax_mag.set_ylim([-MAG_LIM_UT, MAG_LIM_UT])
    ax_mag.set_zlim([-MAG_LIM_UT, MAG_LIM_UT])
    ax_mag.set_xlabel("X (µT)")
    ax_mag.set_ylabel("Y (µT)")
    ax_mag.set_zlabel("Z (µT)")
    ax_mag.set_box_aspect([1, 1, 1])

    (mag_points,) = ax_mag.plot([], [], [], ".", markersize=2, color="#3498db")
    (mag_now,) = ax_mag.plot([0], [0], [0], marker="o", markersize=7, color="#c0392b")
    (mag_center,) = ax_mag.plot([], [], [], marker="x", markersize=10, color="black")
    mag_sphere = [None, None]  # wireframe artist, the (center, radius) it was drawn for

    def update(_):
        with data_lock:
            if latest_zones is None:
                return images
            zones = latest_zones.copy()
            acc = latest_accel
            rates = latest_gyro_rates
            temp = latest_temp
            pkt = latest_pkt
            trail = np.array(mag_trail) if mag_trail else np.zeros((0, 3))

        temp_str = f"{temp:.2f} °C" if temp is not None else "-- °C"
        fig.suptitle(
            f"VL53L5CX ToF, MPU-6050 IMU ({temp_str}), QMC5883P magnetometras | Mažiau = šviesiau | "
            f"Neigiama = pilka | 'q' = išeiti, 's' = išsaugoti mag. kalibraciją\n"
            f"IMU: prarasta {pkt.imu_lost}, FIFO perkrovų {pkt.imu_resets}, "
            f"poslinkių {pkt.imu_misaligned}, I2C klaidų {pkt.imu_errors} | "
            f"mag: prarasta {pkt.mag_lost}, klaidų {pkt.mag_errors} | ToF klaidų {pkt.tof_errors}, perkrovimų {pkt.tof_reinits}",
            fontsize=11,
            fontweight="bold",
        )

        # 1. Update ToF Channel Grids
        for ch in range(navlink.N_TARGETS):
            raw_grid = zones[:, ch].reshape((8, 8))
            masked_grid = np.ma.masked_less(raw_grid, 0)
            images[ch].set_data(masked_grid)

            valid = raw_grid[raw_grid >= 0]
            if valid.size > 0:
                vmin = max(0.0, float(valid.min()))
                vmax = min(MAX_CAP, float(valid.max()))
            else:
                vmin = 0.0
                vmax = MAX_CAP

            if vmin >= vmax:
                if vmax >= MAX_CAP:
                    vmin = max(0.0, MAX_CAP - 1.0)
                    vmax = MAX_CAP
                else:
                    vmax = vmin + 1.0

            images[ch].set_clim(vmin, vmax)
            cbars[ch].update_normal(images[ch])

        # 2. Update 3D Accelerometer Vector
        ax_val, ay_val, az_val = acc
        norm_a = float(np.sqrt(ax_val**2 + ay_val**2 + az_val**2))
        acc_line.set_data([0, ax_val], [0, ay_val])
        acc_line.set_3d_properties([0, az_val])
        acc_tip.set_data([ax_val], [ay_val])
        acc_tip.set_3d_properties([az_val])
        acc_proj.set_data([ax_val, ax_val], [ay_val, ay_val])
        acc_proj.set_3d_properties([0, az_val])
        ax_acc.set_title(
            f"Akselerometras ({'kalibruotas MCU' if pkt.accel_cal_offset is not None else 'nekalibruotas'}): |a| = {norm_a:.3f} g\n(X: {ax_val:+.2f}, Y: {ay_val:+.2f}, Z: {az_val:+.2f})",
            fontsize=10,
            fontweight="bold",
        )

        # 3. Update Gyroscope Bidirectional Bar Chart
        for i, (bar, txt, rate) in enumerate(zip(bars, bar_texts, rates)):
            if rate >= 0:
                bar.set_y(0)
                bar.set_height(rate)
                txt.set_position((i, rate + 15))
                txt.set_va("bottom")
            else:
                bar.set_y(rate)
                bar.set_height(-rate)
                txt.set_position((i, rate - 15))
                txt.set_va("top")
            txt.set_text(f"{rate:+.1f} °/s")

        ax_gyro.set_title(
            f"Giroskopas: X: {rates[0]:+.1f} °/s | Y: {rates[1]:+.1f} °/s | Z: {rates[2]:+.1f} °/s",
            fontsize=10,
            fontweight="bold",
        )

        # 4. Update Magnetometer
        to_ut = 100.0 / pkt.mag_lsb_per_gauss
        if len(trail):
            mag_points.set_data(trail[:, 0], trail[:, 1])
            mag_points.set_3d_properties(trail[:, 2])
            mag_now.set_data([trail[-1, 0]], [trail[-1, 1]])
            mag_now.set_3d_properties([trail[-1, 2]])

        calibrated = pkt.mag_cal_status != 0
        center = np.array(pkt.mag_cal_center) * to_ut
        radius = pkt.mag_cal_radius * to_ut
        if calibrated:
            mag_center.set_data([center[0]], [center[1]])
            mag_center.set_3d_properties([center[2]])
        else:
            mag_center.set_data([], [])
            mag_center.set_3d_properties([])
        key = (tuple(pkt.mag_cal_center), pkt.mag_cal_radius) if calibrated else None
        if key != mag_sphere[1]:
            if mag_sphere[0] is not None:
                mag_sphere[0].remove()
                mag_sphere[0] = None
            if calibrated:
                u, v = np.mgrid[0 : 2 * np.pi : 24j, 0 : np.pi : 12j]
                mag_sphere[0] = ax_mag.plot_wireframe(
                    center[0] + radius * np.cos(u) * np.sin(v),
                    center[1] + radius * np.sin(u) * np.sin(v),
                    center[2] + radius * np.cos(v),
                    color="gray",
                    linewidth=0.4,
                    alpha=0.5,
                )
            mag_sphere[1] = key

        lines = [f"Magnetometras: {MAG_STATUS_LT.get(pkt.mag_cal_status, pkt.mag_cal_status)}"]
        if calibrated and len(trail):
            field = float(np.linalg.norm(trail[-1] - center))
            lines.append(f"|B| = {field:.1f} µT (laukiama {radius:.1f})")
        missing = [f for i, f in enumerate(navlink.MAG_CAL_FACES) if not pkt.mag_cal_faces >> i & 1]
        fit = f"rinkiniai {pkt.mag_cal_bins}/54"
        if pkt.mag_cal_sigma is not None:
            fit += f", σ {pkt.mag_cal_sigma * to_ut:.1f} µT"
        if missing:
            fit += f", trūksta krypčių: {' '.join(missing)}"
        lines.append(fit)
        if pkt.mag_cal_unsaved and pkt.mag_cal_status == 2:
            lines.append("skiriasi nuo išsaugotos: spausk 's'")
        ax_mag.set_title("\n".join(lines), fontsize=9, fontweight="bold")

        return images

    ani = animation.FuncAnimation(fig, update, interval=33, blit=False, cache_frame_data=False)

    try:
        plt.show()
    finally:
        running = False
        print("\nExiting...")


if __name__ == "__main__":
    main()
