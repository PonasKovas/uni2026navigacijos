"""VL53L5CX zones -> 3D points in the device's axes (+X where it looks, +Y left, +Z up).

8x8 zones over a 45 x 45 deg field of view. The zone grid sits on a flat sensor behind a lens,
so the zone centers are evenly spaced in tan(angle), not in angle. Row 0 of the grid is up (+Z)
as show_raw_data.py shows it, column 0 is on the left (+Y).

Check with a flat wall straight ahead: it must come out flat. If it bows (middle nearer or
farther than the edges), DISTANCE_IS_RADIAL is wrong. Check left/right with a hand on one side.
"""

import numpy as np

FOV_DEG = 45.0
GRID = 8
DISTANCE_IS_RADIAL = True       # distance along each zone's ray (False: along +X only)
OFFSET_M = np.array([0.15, 0.0, 0.0])   # ToF position from the tripod's pivot (where the pan and tilt axes meet), device axes
MAX_RANGE_M = 4.0
FRAME_DELAY_S = 0.033           # ready-time minus the middle of the measurement (15 Hz)

_half = np.tan(np.radians(FOV_DEG / 2))
_steps = (GRID / 2 - 0.5 - np.arange(GRID)) / (GRID / 2) * _half  # +edge .. -edge
_tan_left = np.tile(_steps, GRID)      # by column: column 0 = most +Y
_tan_up = np.repeat(_steps, GRID)      # by row: row 0 = most +Z
RAYS = np.column_stack([np.ones(GRID * GRID), _tan_left, _tan_up])  # (64, 3), x = 1
DIRS = RAYS / np.linalg.norm(RAYS, axis=1, keepdims=True)           # unit rays


def points(zones):
    """zones: (64, N_TARGETS) mm, -1 invalid. Returns (points (n, 3) m in device axes, target index (n,))."""
    d = zones.astype(float) / 1000.0
    ok = (d > 0) & (d <= MAX_RANGE_M)
    zone, target = np.nonzero(ok)
    per_zone = DIRS if DISTANCE_IS_RADIAL else RAYS
    p = per_zone[zone] * d[zone, target][:, None] + OFFSET_M
    return p, target

