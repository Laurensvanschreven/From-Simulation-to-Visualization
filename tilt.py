"""Body pitch: the nose dips when braking and the rear squats when accelerating, on a spring with some damping, from
the recorded speed. The wheels stay on the road; only the body turns, about a point between the axles."""
import numpy as np
import pyvista as pv
from scipy.ndimage import gaussian_filter1d

PER_ACCEL = 1.1          # body pitch per acceleration [deg per m/s2]: a little more than a real car, to be seen
MAX_PITCH = 3.5          # [deg]
SPRING_HZ, DAMPING = 1.1, .45
SMOOTH = .25             # the recorded speed smoothed over this [s] before taking its change
PIVOT_Z = .45            # the body turns about this height above the road [m]
STEP = .01               # [s]


class Pitch:
    """Pitch [deg] of a body over a track: positive is nose down."""

    def __init__(self, track):
        t = np.arange(track.t[0], track.t[-1] + STEP, STEP)
        v = gaussian_filter1d(np.interp(t, track.t, track.speed), SMOOTH / STEP, mode="nearest")
        accel = np.gradient(v, STEP)
        goal = np.clip(-PER_ACCEL * accel, -MAX_PITCH, MAX_PITCH)
        w = 2 * np.pi * SPRING_HZ
        p, rate, out = goal[0], 0., np.empty_like(t)
        for k in range(len(t)):                  # spring and damper toward the goal
            rate += STEP * (w * w * (goal[k] - p) - 2 * DAMPING * w * rate)
            p += STEP * rate
            out[k] = p
        self.t, self.pitch = t, out

    def at(self, t):
        return float(np.interp(t, self.t, self.pitch))


def matrix(pitch_deg):
    """Turn the body by pitch_deg about the y axis through (0, 0, PIVOT_Z): positive puts the nose down."""
    a = np.radians(pitch_deg)
    m = np.eye(4)
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = np.cos(a), np.sin(a), -np.sin(a), np.cos(a)
    m[:3, 3] = np.array([0, 0, PIVOT_Z]) - m[:3, :3] @ np.array([0, 0, PIVOT_Z])
    return m


def split_wheels(parts, tyre_color):
    """(body parts, wheel parts): every triangle inside a wheel's disc goes with the wheels. The wheels are found from
    the parts in the tyre color: the axles at the middle of their front and rear halves, the radius from their top."""
    tyre = np.vstack([np.asarray(m.points) for m, c in parts if c == tyre_color])
    R = tyre[:, 2].max() / 2
    axles = [tyre[tyre[:, 0] > 0, 0].mean(), tyre[tyre[:, 0] < 0, 0].mean()]
    half = np.abs(tyre[:, 1]).max()
    body, wheels = [], []
    for mesh, color in parts:
        m = mesh.triangulate() if hasattr(mesh, "triangulate") else mesh
        c = np.asarray(m.cell_centers().points)
        inside = (c[:, 2] < 2 * R + .03) & (np.abs(c[:, 1]) > half - .42) & \
            np.any([np.abs(c[:, 0] - a) < R + .03 for a in axles], axis=0)
        for keep, out in ((~inside, body), (inside, wheels)):
            if keep.any():
                piece = m.extract_cells(np.flatnonzero(keep)).extract_surface()
                if "rgb" in m.point_data and "rgb" not in piece.point_data:
                    continue
                out.append((pv.PolyData(piece), color))
    return body, wheels
