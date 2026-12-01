"""Small rotation helpers. Quaternions are (w, x, y, z) numpy arrays, matrices 3x3.

Convention used everywhere: a body orientation is the rotation body -> world, so
v_world = R @ v_body. World: Z up. Body: the IMU axes (+X is where the device looks).
"""

import numpy as np


def skew(v):
    """[v]x: skew(a) @ b == cross(a, b)."""
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_exp(rotvec):
    """Quaternion of the rotation by |rotvec| radians about rotvec."""
    angle = np.linalg.norm(rotvec)
    if angle < 1e-12:
        return np.array([1.0, *(0.5 * np.asarray(rotvec))])
    axis = np.asarray(rotvec) / angle
    return np.array([np.cos(angle / 2), *(np.sin(angle / 2) * axis)])


def quat_normalize(q):
    q = q / np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def quat_to_matrix(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quat(m):
    """Proper rotation matrix -> unit quaternion."""
    t = np.trace(m)
    if t > 0:
        s = 2 * np.sqrt(t + 1)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + m[i, i] - m[j, j] - m[k, k])
        q = [0.0] * 4
        q[0] = (m[k, j] - m[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (m[j, i] + m[i, j]) / s
        q[1 + k] = (m[k, i] + m[i, k]) / s
    return quat_normalize(np.array(q))


def angle_between(a, b):
    """Angle in radians between two rotation matrices."""
    c = (np.trace(a.T @ b) - 1) / 2
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def yaw_pitch_roll(r):
    """Angles in degrees of body -> world matrix r, for a device looking along body +X:
    yaw = heading of +X (left turn positive), pitch = +X above the horizon (looking up positive),
    roll = about +X (right side down positive). ZYX order."""
    yaw = np.degrees(np.arctan2(r[1, 0], r[0, 0]))
    pitch = np.degrees(np.arcsin(np.clip(r[2, 0], -1.0, 1.0)))
    roll = np.degrees(np.arctan2(r[2, 1], r[2, 2]))
    return float(yaw), float(pitch), float(roll)


def level_orientation(up_body):
    """Body -> world rotation with world Z along `up_body` (gravity reaction, e.g. a still accel
    reading) and yaw 0: body +X's horizontal part along world +X (body +Y if X points nearly up)."""
    z = np.asarray(up_body, dtype=float)
    z = z / np.linalg.norm(z)
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = ref - (ref @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.vstack([x, y, z])  # rows: world axes in body coordinates
