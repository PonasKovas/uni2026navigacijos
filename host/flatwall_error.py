"""How far a map_room.py scan is from the flat walls, floor and ceiling it shows.

    python flatwall_error.py scans/scan_20261203_125403_1.ply
    python flatwall_error.py scans/scan_20261203_125403_1.ply --no-confirm   # take the found planes as they are

Steps:
  1. planes are found in the scan (RANSAC) and named wall, floor or ceiling
  2. a window shows them: click a plane's button to rename it or leave it out, the slider sets
     how far (cm) a point may be from a plane to count as part of it, "+" looks for one more
     plane in the gray points (those in no plane). Every change refits at once
  3. "Skaičiuoti" computes each point's error (signed distance to its plane, + = closer to the
     device than the surface) and prints the numbers. The figure (saved next to the scan as
     <scan>_paklaida.png) draws the fitted planes in 3D, each spot colored by the weighted mean
     error of the points near it (Gaussian, --smooth 8 cm wide): red = closer, green = on it,
     blue = farther; spots with too few points near are left out. <scan>_paklaida.gif is the
     same figure turning a full circle around the vertical. <scan>_paklaida_kampas.png is the
     mean error against the incidence angle (0 = the ray hits the surface straight on), one
     line per plane: straight on reads too far, glancing too close

Every plane is fitted freely to its points (least squares), at any angle: the accelerometer and
the ToF sensor are not rigidly aligned, so the scan's +Z is a little off and a real wall may
lean in it. "polinkis" in the printout is that lean: the fitted plane's angle from vertical (a
wall) or horizontal (floor, ceiling). It should be about the same in every scan.
"""

import argparse
import io
import multiprocessing
import os
import pathlib

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.widgets import Button, Slider
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 - registers 3D projection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image

from lib import room_map

# --- look (light, as map_room.py; the result figure on white, for slides) ---
BG = "#f6f7fa"
TEXT = "#1f2330"
MUTED = "#6b7285"
EDGE = "#d5d9e2"
WARN = "#d64545"
UNUSED = "#b8bcc6"
PLANE_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")  # fixed order
ERROR_CMAP = LinearSegmentedColormap.from_list(  # - = too far (blue), 0 = right (green), + = too close (red)
    "paklaida", ["#104281", "#2a78d6", "#1baf7a", "#eda100", "#e34948", "#9b1c1c"])

KINDS = ("siena", "grindys", "lubos", "nenaudoti")  # click order
KIND_NAME = {"siena": "Siena", "grindys": "Grindys", "lubos": "Lubos", "nenaudoti": "Nenaudoti"}

DETECT_M = 0.04        # RANSAC inlier distance
RANSAC_ITERS = 500
MIN_PLANE_FRAC = 0.05  # a plane found at the start needs this share of the scan (and >= MIN_PLANE_PTS)
MIN_PLANE_PTS = 100
MIN_ADDED_PTS = 15     # "+" in the window: smaller planes, the user sees whether it is real
AVOID_M = 0.5          # "+": a new plane this close and parallel to an old one is the old one
SNAP_DEG = 20          # planes searched for: within this of vertical or horizontal
MAX_PLANES = len(PLANE_COLORS)
MIN_WEIGHT = 2.0       # error map: a spot needs about this many points within the smoothing width
ANGLE_BIN_DEG = 10     # error vs incidence angle: bin width, and points a bin needs to be shown
MIN_BIN_PTS = 30
FIG_SIZE = (9, 8)
GIF_FRAMES = 120       # the turning GIF: 3 deg per frame, 6 s a turn
GIF_FPS = 20
GIF_DPI = 80


class Plane:
    def __init__(self, kind, n, d):
        self.kind, self.n, self.d = kind, n, d  # points p on it: n @ p = d; n points toward the device

    def signed(self, pts):
        return pts @ self.n - self.d


def fit(pts):
    """(n, d) of the least squares plane through pts, n turned toward the origin (the device)."""
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    n = vt[2]
    d = n @ c
    return (-n, -d) if d > 0 else (n, d)


def guess_kind(n, d):
    if abs(n[2]) > np.cos(np.radians(45)):
        return "grindys" if n[2] * d < 0 else "lubos"  # plane height z = n_z * d
    return "siena"


def lean_deg(kind, n):
    """The plane's angle from vertical (a wall) or horizontal (floor, ceiling)."""
    up = np.degrees(np.arccos(np.clip(abs(n[2]), 0, 1)))  # normal from +Z
    return 90 - up if kind == "siena" else up


def duplicate(p, others):
    """p is (nearly) parallel to and within AVOID_M of one of others."""
    return any(abs(p.n @ q.n) > np.cos(np.radians(SNAP_DEG)) and abs(p.d - q.d * (p.n @ q.n)) < AVOID_M
               for q in others)


def ransac(pts, rng, avoid=()):
    """Mask of the biggest set of pts within DETECT_M of one plane through 3 of them. Only planes
    near vertical or horizontal (a room has no others), and not (nearly) parallel to and within
    AVOID_M of one in avoid: that is a stray layer of it."""
    best = np.zeros(len(pts), bool)
    for _ in range(RANSAC_ITERS):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        if np.sin(np.radians(SNAP_DEG)) < abs(n[2]) < np.cos(np.radians(SNAP_DEG)):
            continue
        if duplicate(Plane("", n, n @ a), avoid):
            continue
        inl = np.abs((pts - a) @ n) < DETECT_M
        if inl.sum() > best.sum():
            best = inl
    return best


def find_plane(pts, rng, min_pts, avoid=()):
    """A new Plane in pts (named by its angle), or None if no plane has min_pts points."""
    if len(pts) < min_pts:
        return None
    inl = ransac(pts, rng, avoid)
    if inl.sum() < min_pts:
        return None
    n, d = fit(pts[inl])
    return Plane(guess_kind(n, d), n, d)


def assign(pts, planes, thr):
    """Per point the index of the nearest used plane within thr, -1 = none."""
    label = np.full(len(pts), -1)
    used = [i for i, p in enumerate(planes) if p.kind != "nenaudoti"]
    if not used:
        return label
    dist = np.abs(np.column_stack([planes[i].signed(pts) for i in used]))
    j = dist.argmin(axis=1)
    ok = dist[np.arange(len(pts)), j] < thr
    label[ok] = np.array(used)[j[ok]]
    return label


def refine(pts, planes, thr):
    """Refit every used plane to its points until the split settles."""
    label = assign(pts, planes, thr)
    for _ in range(20):
        for i, p in enumerate(planes):
            if p.kind != "nenaudoti" and (label == i).sum() >= 3:
                p.n, p.d = fit(pts[label == i])
        new = assign(pts, planes, thr)
        if np.array_equal(new, label):
            break
        label = new
    return label


def plane_axes(n):
    """(right, up) unit vectors in the plane: a wall as seen from the device (up = +Z), a floor
    or ceiling as seen from above (right = +X, up = +Y)."""
    if abs(n[2]) > 0.9:
        r = np.array([1.0, 0, 0]) - n[0] * n
        r /= np.linalg.norm(r)
        return r, np.cross(n, r) * np.sign(n[2])
    r = np.cross(-n, [0.0, 0, 1])
    r /= np.linalg.norm(r)
    return r, np.cross(r, -n)


def names(planes):
    """Display names; "Siena 1", "Siena 2" when a type repeats."""
    kinds = [p.kind for p in planes]
    out, seen = [], {}
    for k in kinds:
        seen[k] = seen.get(k, 0) + 1
        out.append(KIND_NAME[k] + (f" {seen[k]}" if kinds.count(k) > 1 else ""))
    return out


def lt(x, digits=1):
    """Number with a decimal comma, for on-screen text."""
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def light(color, amount):
    return tuple(1 - (1 - c) * (1 - amount) for c in to_rgb(color))


def set_view_3d(ax, pts):
    """Equal scale on all axes, seen from behind the device (at the origin) toward the points."""
    c = pts.mean(axis=0)
    ax.view_init(elev=25, azim=np.degrees(np.arctan2(-c[1], -c[0])))
    mid = (pts.max(0) + pts.min(0)) / 2
    r = (pts.max(0) - pts.min(0)).max() / 2
    ax.set_xlim(mid[0] - r, mid[0] + r)
    ax.set_ylim(mid[1] - r, mid[1] + r)
    ax.set_zlim(mid[2] - r, mid[2] + r)
    ax.set_box_aspect((1, 1, 1))


# ---------------------------------------------------------------- step 2: confirm / correct

def confirm(pts, planes, thr, rng, title):
    """The correction window. Returns the final split (label per point), or None if closed."""
    state = {"label": refine(pts, planes, thr), "thr": thr, "done": False, "msg": ""}

    fig = plt.figure(figsize=(14, 8.5), facecolor=BG)
    fig.canvas.manager.set_window_title(f"Plokštumos: {title}")
    ax3d = fig.add_axes([0.0, 0.03, 0.6, 0.92], projection="3d")
    fig.text(0.63, 0.94, "Ar plokštumos rastos teisingai?", fontsize=15, weight="bold", color=TEXT)
    fig.text(0.63, 0.905, "Spausk plokštumą, kad pakeistum jos pavadinimą arba ją išmestum.",
             fontsize=10, color=MUTED)
    msg = fig.text(0.63, 0.2, "", fontsize=10, color=WARN)

    rows = []
    for i in range(MAX_PLANES):
        bax = fig.add_axes([0.63, 0.80 - i * 0.085, 0.34, 0.072])
        b = Button(bax, "")
        b.label.set_fontsize(10)
        b.label.set_color(TEXT)
        b.on_clicked(lambda _e, i=i: cycle(i))
        rows.append((bax, b))
    sax = fig.add_axes([0.70, 0.245, 0.22, 0.03], facecolor=EDGE)
    slider = Slider(sax, "Riba, cm", 2, 40, valinit=thr * 100, valstep=1, color=MUTED)
    slider.label.set_color(TEXT)
    slider.valtext.set_color(TEXT)
    add_b = Button(fig.add_axes([0.63, 0.08, 0.16, 0.07]), "+ ieškoti dar vienos", color="#ffffff", hovercolor=EDGE)
    go_b = Button(fig.add_axes([0.81, 0.08, 0.16, 0.07]), "Skaičiuoti  →", color=light("#1e9e57", 0.75),
                  hovercolor=light("#1e9e57", 0.55))
    for b in (add_b, go_b):
        b.label.set_fontsize(11)
        b.label.set_color(TEXT)

    def redraw():
        label = state["label"]
        for i, (bax, b) in enumerate(rows):
            bax.set_visible(i < len(planes))
            if i >= len(planes):
                continue
            p = planes[i]
            count = (label == i).sum()
            used = p.kind != "nenaudoti"
            color = PLANE_COLORS[i] if used else UNUSED
            b.color, b.hovercolor = light(color, 0.75), light(color, 0.55)
            bax.set_facecolor(b.color)
            if not used:
                info = "neskaičiuojama"
            elif count < 3:
                info = "per mažai taškų"
            else:
                info = f"{count} tšk., {lt(lean_deg(p.kind, p.n))}° nuo " + \
                    ("vertikalės" if p.kind == "siena" else "horizontalės")
            b.label.set_text(f"{i + 1}.  {KIND_NAME[p.kind]}\n{info}")
        msg.set_text(state["msg"])

        ax3d.cla()
        ax3d.set_facecolor(BG)
        free = label == -1
        ax3d.scatter(*pts[free].T, s=2, color=UNUSED, alpha=0.5, depthshade=False)
        for i, p in enumerate(planes):
            mine = pts[label == i]
            if p.kind == "nenaudoti" or len(mine) < 3:
                continue
            ax3d.scatter(*mine.T, s=3, color=PLANE_COLORS[i], depthshade=False)
            r, u = plane_axes(p.n)
            a, b = mine @ r, mine @ u
            (a0, a1), (b0, b1) = np.percentile(a, [1, 99]), np.percentile(b, [1, 99])
            o = p.n * p.d
            quad = [o + aa * r + bb * u for aa, bb in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))]
            ax3d.add_collection3d(Poly3DCollection([quad], facecolor=PLANE_COLORS[i], alpha=0.25,
                                                   edgecolor=PLANE_COLORS[i], linewidth=1.5))
        ax3d.scatter(0, 0, 0, s=60, color=TEXT, marker="^", depthshade=False)
        set_view_3d(ax3d, np.vstack([pts, [[0, 0, 0]]]))
        ax3d.set_xlabel("x, m")
        ax3d.set_ylabel("y, m")
        ax3d.set_zlabel("z, m")
        fig.canvas.draw_idle()

    def update():
        state["label"] = refine(pts, planes, state["thr"])
        redraw()

    def cycle(i):
        if i >= len(planes):
            return
        planes[i].kind = KINDS[(KINDS.index(planes[i].kind) + 1) % len(KINDS)]
        state["msg"] = ""
        update()

    def on_slider(v):
        state["thr"] = v / 100
        update()

    def add(_e):
        if len(planes) >= MAX_PLANES:
            state["msg"] = f"Daugiausia {MAX_PLANES} plokštumos."
        else:
            used = [q for q in planes if q.kind != "nenaudoti"]
            p = find_plane(pts[state["label"] == -1], rng, MIN_ADDED_PTS, used)
            if p is not None:
                planes.append(p)
                update()
                if duplicate(p, used):  # the refit pulled it onto an old one
                    planes.pop()
                    p = None
                    state["label"] = refine(pts, planes, state["thr"])
            state["msg"] = "" if p is not None else \
                f"Daugiau plokštumų nerasta (reikia ≥ {MIN_ADDED_PTS} pilkų taškų vienoje plokštumoje)."
        redraw()

    def go(_e):
        if not any(p.kind != "nenaudoti" and (state["label"] == i).sum() >= 3 for i, p in enumerate(planes)):
            state["msg"] = "Nėra nė vienos naudojamos plokštumos su taškais."
            redraw()
            return
        state["done"] = True
        plt.close(fig)

    slider.on_changed(on_slider)
    add_b.on_clicked(add)
    go_b.on_clicked(go)
    redraw()
    plt.show()
    return state["label"] if state["done"] else None


# ---------------------------------------------------------------- step 3: errors

def smooth_map(a, b, values, sigma):
    """values at points (a, b) spread over a grid (step sigma / 2) as a Gaussian weighted mean
    (width sigma). Returns grid node coordinates ga, gb and the map (len(gb), len(ga)), NaN where
    fewer than MIN_WEIGHT points' worth of weight is near. The points are first summed into the
    grid cells, then the sums and counts are blurred: fast, and the same up to half a step."""
    step = sigma / 2
    ga = np.arange(a.min() - 3 * sigma, a.max() + 3 * sigma + step, step)  # margin >= the kernel
    gb = np.arange(b.min() - 3 * sigma, b.max() + 3 * sigma + step, step)
    ia = np.round((a - ga[0]) / step).astype(int)
    ib = np.round((b - gb[0]) / step).astype(int)
    total = np.zeros((len(gb), len(ga)))
    count = np.zeros((len(gb), len(ga)))
    np.add.at(total, (ib, ia), values)
    np.add.at(count, (ib, ia), 1)
    kernel = np.exp(-0.5 * (np.arange(-6, 7) * step / sigma) ** 2)  # out to 3 sigma

    def blur(g):
        g = np.apply_along_axis(np.convolve, 0, g, kernel, mode="same")
        return np.apply_along_axis(np.convolve, 1, g, kernel, mode="same")

    weight = blur(count)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = blur(total) / weight
    out[weight < MIN_WEIGHT] = np.nan
    return ga, gb, out


def surface(p, pts, err, sigma):
    """Plane p as quads (n, 4, 3) over where its points are, and each quad's smoothed error."""
    r, u = plane_axes(p.n)
    ga, gb, m = smooth_map(pts @ r, pts @ u, err, sigma)
    corners = np.stack([m[:-1, :-1], m[:-1, 1:], m[1:, 1:], m[1:, :-1]], axis=-1)
    ok = ~np.isnan(corners).any(axis=-1)
    j, k = np.nonzero(ok)
    a = np.stack([ga[k], ga[k + 1], ga[k + 1], ga[k]], axis=-1)
    b = np.stack([gb[j], gb[j], gb[j + 1], gb[j + 1]], axis=-1)
    return p.n * p.d + a[..., None] * r + b[..., None] * u, corners[ok].mean(axis=-1)


def results(pts, planes, label, thr, sigma, stem):
    used = [i for i, p in enumerate(planes) if p.kind != "nenaudoti" and (label == i).sum() >= 3]
    name = names(planes)
    err = np.zeros(len(pts))  # cm, per point
    for i in used:
        err[label == i] = planes[i].signed(pts[label == i]) * 100

    # --- numbers ---
    def row(title, e, extra=""):
        ae = np.abs(e)
        print(f"{title:<12}{len(e):>7}{np.sqrt(np.mean(e ** 2)):>8.2f}{np.median(ae):>9.2f}"
              f"{np.percentile(ae, 95):>9.2f}{ae.max():>9.2f}{extra}")

    print(f"\n{stem}: {len(pts)} taškų, {np.isin(label, used).sum()} priskirta plokštumoms "
          f"(riba {thr * 100:.0f} cm)")
    print(f"{'plokštuma':<12}{'taškų':>7}{'RMS':>8}{'|e| med':>9}{'|e| 95%':>9}{'|e| max':>9}{'polinkis':>10}"
          f"{'iki jos':>9}")
    print(f"{'':<12}{'':>7}{'cm':>8}{'cm':>9}{'cm':>9}{'cm':>9}{'°':>10}{'m':>9}")
    for i in used:
        row(name[i], err[label == i], f"{lean_deg(planes[i].kind, planes[i].n):>10.2f}{abs(planes[i].d):>9.3f}")
    row("visos", err[np.isin(label, used)])
    print("polinkis: plokštumos kampas nuo vertikalės (siena) arba horizontalės (grindys, lubos); "
          "iki jos: atstumas nuo prietaiso")
    floors = [i for i in used if planes[i].kind == "grindys"]
    ceils = [i for i in used if planes[i].kind == "lubos"]
    if len(floors) == 1 and len(ceils) == 1:
        f, c = planes[floors[0]], planes[ceils[0]]
        print(f"atstumas grindys–lubos: {abs(f.d) + abs(c.d):.3f} m (prietaisas {abs(f.d):.3f} m virš grindų; "
              f"grindys ir lubos {np.degrees(np.arccos(np.clip(abs(f.n @ c.n), 0, 1))):.2f}° nelygiagrečios)")

    # --- the fitted planes in 3D, colored by the (smoothed) error of the points near each spot ---
    quads, values = [], []
    for i in used:
        q, v = surface(planes[i], pts[label == i], err[label == i], sigma)
        quads.append(q)
        values.append(v)
    quads, values = np.concatenate(quads), np.concatenate(values)
    lim = max(1.0, np.ceil(np.percentile(np.abs(values), 95)))  # the rest saturates

    fig, ax = error_figure(plt.figure(figsize=FIG_SIZE, facecolor="white"), quads, values, lim)
    png = stem.with_name(f"{stem.name}_paklaida.png")
    fig.savefig(png, dpi=200, facecolor="white")
    print(f"išsaugota: {png}")

    # --- the same, turning a full circle around Z, as a looping GIF; frames drawn in parallel
    # (the 3D projection of ~15k quads is ~0.75 s a frame) ---
    gif = stem.with_name(f"{stem.name}_paklaida.gif")
    print(f"daroma {gif.name} ({GIF_FRAMES} kadrų)...")
    azims = ax.azim + 360 * np.arange(GIF_FRAMES) / GIF_FRAMES
    workers = max(1, os.cpu_count() // 2)  # hyperthreads only slow it down
    jobs = [(quads, values, lim, ax.elev, chunk) for chunk in np.array_split(azims, workers)]
    # fresh processes ("fork" copies numpy's busy BLAS threads and the children spin forever),
    # each with a one-thread BLAS (inherited from the environment, read when numpy loads)
    blas = os.environ.get("OPENBLAS_NUM_THREADS")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            parts = pool.map(gif_frames, jobs)
    finally:
        if blas is None:
            del os.environ["OPENBLAS_NUM_THREADS"]
        else:
            os.environ["OPENBLAS_NUM_THREADS"] = blas
    frames = [Image.open(io.BytesIO(b)).convert("RGB") for part in parts for b in part]
    palette = frames[0].quantize(256)  # one palette for all: no flicker
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=1000 // GIF_FPS, loop=0)
    print(f"išsaugota: {gif}")

    # --- mean error against the angle the ray meets the surface at (0 = straight on) ---
    fig, ax = plt.subplots(figsize=(8, 5), facecolor="white", layout="constrained")
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(EDGE)
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.axhline(0, color=MUTED, linewidth=1)
    edges = np.arange(0, 90 + ANGLE_BIN_DEG, ANGLE_BIN_DEG)
    right = 0
    for i in used:
        mine = pts[label == i]
        angle = np.degrees(np.arccos(np.abs(mine @ planes[i].n) / np.linalg.norm(mine, axis=1)))
        idx = np.digitize(angle, edges) - 1
        x, y = [], []
        for k in range(len(edges) - 1):
            e = err[label == i][idx == k]
            if len(e) >= MIN_BIN_PTS:
                x.append((edges[k] + edges[k + 1]) / 2)
                y.append(e.mean())
        ax.plot(x, y, color=PLANE_COLORS[i], linewidth=2, marker="o", markersize=6, label=name[i])
        right = max([right, *x])
    ax.set_xlim(0, right + ANGLE_BIN_DEG / 2)
    ax.set_xticks(edges[edges <= right + ANGLE_BIN_DEG / 2])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}°"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: lt(v, 0)))
    ax.grid(axis="y", color=EDGE, linewidth=0.6)
    ax.set_xlabel("kritimo kampas (0° = tiesiai į paviršių)", color=TEXT, fontsize=11)
    ax.set_ylabel("vidutinė paklaida, cm", color=TEXT, fontsize=11)
    ax.text(1.0, 1.0, "per arti ↑", transform=ax.transAxes, ha="right", va="top", color=MUTED, fontsize=10)
    ax.text(1.0, 0.0, "per toli ↓", transform=ax.transAxes, ha="right", va="bottom", color=MUTED, fontsize=10)
    if len(used) > 1:
        ax.legend(frameon=False, labelcolor=TEXT, loc="upper left")
    angle_png = stem.with_name(f"{stem.name}_paklaida_kampas.png")
    fig.savefig(angle_png, dpi=200, facecolor="white")
    print(f"išsaugota: {angle_png}")
    plt.show()


def error_figure(fig, quads, values, lim):
    """The result figure on fig: the quads colored by values (cm, -lim..lim), the device, the key."""
    norm = Normalize(-lim, lim)
    ax = fig.add_axes([0.06, 0.04, 0.74, 0.92], projection="3d")
    ax.set_facecolor("white")
    colors = ERROR_CMAP(norm(values))
    ax.add_collection3d(Poly3DCollection(quads, facecolors=colors, edgecolors=colors, linewidths=0.3))
    ax.scatter(0, 0, 0, s=70, color=TEXT, marker="^", depthshade=False)
    set_view_3d(ax, np.vstack([quads.reshape(-1, 3), [[0, 0, 0]]]))
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((0.97, 0.97, 0.98, 1))
        a.label.set_color(TEXT)
    ax.tick_params(colors=MUTED)
    ax.set_xlabel("x, m")
    ax.set_ylabel("y, m")
    ax.set_zlabel("z, m")
    cb = fig.colorbar(ScalarMappable(norm, ERROR_CMAP), cax=fig.add_axes([0.84, 0.25, 0.025, 0.55]), extend="both")
    cb.set_label("paklaida, cm", color=TEXT, fontsize=11)
    cb.ax.tick_params(colors=MUTED)
    cb.ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: lt(v, 0)))
    cb.outline.set_edgecolor(EDGE)
    cb.ax.text(0.5, 1.06, "per arti", transform=cb.ax.transAxes, ha="center", va="bottom", color=TEXT, fontsize=10)
    cb.ax.text(0.5, -0.06, "per toli", transform=cb.ax.transAxes, ha="center", va="top", color=TEXT, fontsize=10)
    return fig, ax


def gif_frames(job):
    """In a worker process: PNG bytes of the error figure at each of the azimuths."""
    quads, values, lim, elev, azims = job
    fig, ax = error_figure(Figure(figsize=FIG_SIZE, facecolor="white"), quads, values, lim)
    out = []
    for azim in azims:
        ax.view_init(elev=elev, azim=azim)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=GIF_DPI, facecolor="white")
        out.append(buf.getvalue())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scan", type=pathlib.Path, help="a .ply from map_room.py")
    ap.add_argument("--threshold", type=float, default=15, help="cm: max distance of a plane's point (default 15)")
    ap.add_argument("--smooth", type=float, default=8, help="cm: how wide the error map is smoothed (default 8)")
    ap.add_argument("--planes", type=int, default=3, help="how many planes to look for at the start (default 3)")
    ap.add_argument("--no-confirm", action="store_true", help="skip the correction window")
    args = ap.parse_args()

    pts, _ = room_map.load_ply(args.scan)
    rng = np.random.default_rng(0)
    min_pts = max(MIN_PLANE_PTS, int(MIN_PLANE_FRAC * len(pts)))
    thr = args.threshold / 100

    planes, left = [], np.ones(len(pts), bool)
    for _ in range(min(args.planes, MAX_PLANES)):
        p = find_plane(pts[left], rng, min_pts)
        if p is None:
            break
        planes.append(p)
        left &= np.abs(p.signed(pts)) >= thr  # the whole band: a ToF wall is ~15 cm thick
    if not planes:
        raise SystemExit(f"{args.scan}: no plane with >= {min_pts} points found")

    if args.no_confirm:
        label = refine(pts, planes, thr)
    else:
        label = confirm(pts, planes, thr, rng, args.scan.name)
        if label is None:
            raise SystemExit("window closed without 'Skaičiuoti': nothing computed")
    results(pts, planes, label, thr, args.smooth / 100, args.scan.with_suffix(""))


if __name__ == "__main__":
    main()
