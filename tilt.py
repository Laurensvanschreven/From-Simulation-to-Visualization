"""Body pitch: makes vehicles look heavy. When a vehicle brakes its nose dips, when it accelerates its rear squats.

The pitch is computed from the track's speed: acceleration sets a target angle, and the body follows that target as a
damped spring, so it overshoots a little and settles, like a real suspension. Only the body turns, about a point
between the axles; the wheels stay on the road."""
import numpy as np
import pyvista as pv
from scipy.ndimage import gaussian_filter1d

PER_ACCEL = 1.1          # pitch per unit of acceleration [deg per m/s2]; exaggerated a little so it can be seen
MAX_PITCH = 3.5          # the pitch never exceeds this [deg]
SPRING_HZ, DAMPING = 1.1, .45   # suspension: natural frequency [Hz] and damping ratio (1 would not overshoot)
SMOOTH = .25             # the speed is smoothed over this time before differentiating, against measurement noise [s]
PIVOT_Z = .45            # height above the road of the point the body turns about [m]
STEP = .01               # time step of the spring simulation [s]


class Pitch:
    """The body pitch over a whole track, computed once; at(t) gives it in degrees, positive is nose down.
    track: anything with arrays t [s] and speed [m/s]."""

    def __init__(self, track):
        t = np.arange(track.t[0], track.t[-1] + STEP, STEP)
        v = gaussian_filter1d(np.interp(t, track.t, track.speed), SMOOTH / STEP, mode="nearest")
        accel = np.gradient(v, STEP)
        goal = np.clip(-PER_ACCEL * accel, -MAX_PITCH, MAX_PITCH)
        w = 2 * np.pi * SPRING_HZ
        p, rate, out = goal[0], 0., np.empty_like(t)
        for k in range(len(t)):                  # the body is pulled toward the target angle by a spring and slowed
                                                 # by a damper, stepped forward in time (semi-implicit Euler)
            rate += STEP * (w * w * (goal[k] - p) - 2 * DAMPING * w * rate)
            p += STEP * rate
            out[k] = p
        self.t, self.pitch = t, out

    def at(self, t):
        return float(np.interp(t, self.t, self.pitch))


def matrix(pitch_deg):
    """The 4x4 transform that pitches a body by pitch_deg about the sideways (y) axis at height PIVOT_Z;
    positive puts the nose (+x) down."""
    a = np.radians(pitch_deg)
    m = np.eye(4)
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = np.cos(a), np.sin(a), -np.sin(a), np.cos(a)
    m[:3, 3] = np.array([0, 0, PIVOT_Z]) - m[:3, :3] @ np.array([0, 0, PIVOT_Z])
    return m


def split_wheels(parts, tyre_color):
    """Splits a vehicle model into (body parts, wheel parts), so the body can pitch while the wheels stay on the road.

    parts: (mesh, color) pairs of a vehicle looking to +x. The wheels are found from the parts in tyre_color: their
    radius from the highest tyre point, the front and rear axle from the mean x of the tyre points ahead of and
    behind the middle. Every triangle inside a wheel's disc, near the vehicle's sides, goes with the wheels; all other
    triangles go with the body. A piece that loses its per-point colors in the split is left out."""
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
