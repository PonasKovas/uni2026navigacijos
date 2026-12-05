"""ToF points placed in the world (Z up, origin = the tripod's pivot, yaw 0 = start direction).

Space around the pivot is split into direction bins (BIN_DEG x BIN_DEG of azimuth x elevation),
each holding the latest point per target. So the map's size stays bounded, looking somewhere
again replaces what was there (things that moved don't pile up), and an empty bin = a direction
never measured.
"""

import numpy as np

from lib import navlink

BIN_DEG = 2.0
N_AZ = int(360 / BIN_DEG)
N_EL = int(180 / BIN_DEG)


def bins(p):
    """World points (n, 3) -> (azimuth bin, elevation bin). Azimuth 0 = +X, positive = left."""
    az = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
    el = np.degrees(np.arctan2(p[:, 2], np.hypot(p[:, 0], p[:, 1])))
    i = np.clip(((az + 180) / BIN_DEG).astype(int), 0, N_AZ - 1)
    j = np.clip(((el + 90) / BIN_DEG).astype(int), 0, N_EL - 1)
    return i, j


class RoomMap:
    def __init__(self):
        self.clear()

    def clear(self):
        self.points = np.full((N_AZ, N_EL, navlink.N_TARGETS, 3), np.nan)
        self.frames = 0

    def add(self, R, p_device, target):
        """R: device -> world at the frame's time, p_device/target from tof.points()."""
        if len(p_device) == 0:
            return
        p = p_device @ R.T
        i, j = bins(p)
        self.points[i, j, target] = p
        self.frames += 1

    def snapshot(self):
        """(points (n, 3), target (n,), distance panorama (N_EL, N_AZ) of the nearest target, NaN = none)."""
        ok = ~np.isnan(self.points[..., 0])
        i, j, t = np.nonzero(ok)
        dist = np.linalg.norm(self.points, axis=-1)
        pano = np.nanmin(np.where(ok, dist, np.inf), axis=2)
        pano[np.isinf(pano)] = np.nan
        return self.points[i, j, t], t, pano.T


def save_ply(path, points, target, comments=()):
    """Points (n, 3) m and their ToF target index as an ASCII PLY point cloud (CloudCompare,
    MeshLab, Open3D read it)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    head = ["ply", "format ascii 1.0", *(f"comment {c}" for c in comments),
            f"element vertex {len(points)}", "property float x", "property float y", "property float z",
            "property uchar target", "end_header"]
    with open(path, "w") as f:
        f.write("\n".join(head) + "\n")
        np.savetxt(f, np.column_stack([points, target]), fmt=["%.4f", "%.4f", "%.4f", "%d"])


def load_ply(path):
    """(points (n, 3) m, target (n,)) back from a save_ply file."""
    head = []
    with open(path) as f:
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: no end_header, not a save_ply file")
            if line.strip() == "end_header":
                break
            head.append(line.split())
        props = [h[-1] for h in head if h[0] == "property"]
        if props != ["x", "y", "z", "target"]:
            raise ValueError(f"{path}: properties {props}, expected x y z target")
        n = next(int(h[2]) for h in head if h[:2] == ["element", "vertex"])
        data = np.loadtxt(f, ndmin=2)
    if data.shape != (n, 4):
        raise ValueError(f"{path}: {data.shape[0]} points, the header says {n}")
    return data[:, :3], data[:, 3].astype(int)
