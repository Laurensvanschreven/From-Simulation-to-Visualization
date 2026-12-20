"""The kinematic bicycle model, and the drive shown in the animation; shared by diagram.py (left half) and
model3d.py (right half).

The bicycle model treats the four-wheeled shuttle as two virtual wheels on its centerline: a rear one at the point I,
which moves straight ahead without slipping sideways, and a steered front one at F, the wheelbase L ahead of it. The
vehicle then turns about the instantaneous center of rotation (ICR), which lies on the line through I square to the
vehicle, at a distance L / tan(delta) for the steering angle delta. The equations, as in the shuttle model's paper:

    dx/dt = v cos(psi),   dy/dt = v sin(psi),   dpsi/dt = v tan(delta) / L

The parameters are those of the EZ10 shuttle fitted in the paper "From Proving Ground to Simulation". The drive is
made up: a steering and speed profile within the model's limits, integrated with the equations above."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))         # the repository's own modules (scene, vehicles, colors)

SIZE, FPS = (1920, 1080), 30                       # the video, both halves together [px], frames per second
L, E = 2.80, 0.833                 # wheelbase L; distance from the no-slip point I forward to the center G [m]
LENGTH, WIDTH = 4.05, 1.892        # the shuttle's body [m]
AXLE, TRACK = 1.40, 1.672          # the real axles' distance before and behind G; distance between left and right
                                   # wheels [m] (the four real wheels, drawn in gray)
WHEEL = (.62, .24)                 # a wheel seen from above: length and width [m]

INK = "#1d1f24"                    # symbols and labels
GHOST = "#a9adb5"                  # the real wheels and the body outline
BODY = "#f1f2f4"
GLASS = "#cfd6dc"
STEER = "#d9472b"                  # the steering angle delta and everything it turns
TURN = "#2f62b8"                   # the turning center and its radius
PATH = "#2f62b8"                   # the path driven

# the shuttle's limits as fitted in the paper: steering angle [deg], steering rate [deg/s], acceleration and
# braking [m/s2]; the drive below stays within them (checked in Motion)
MAX_STEER, MAX_RATE, MAX_ACCEL, MAX_BRAKE = 29.2, 10.3, .57, 4.40
# The drive as (time [s], steering angle [deg]) and (time [s], speed [m/s]) keys, eased between them: a left turn
# that steers straight through into a right turn and back into a left turn. As the steering passes zero, the
# turning center runs away to infinity on one side and comes back from the other, which the animation shows.
DELTA_KEYS = [(2, 0), (6.5, 28), (10, 28), (18.5, -28), (22, -28), (30.5, 28), (33, 28), (37.5, 0)]
SPEED_KEYS = [(0, 0), (5, 1.8), (37, 1.8), (40, 0)]
DURATION, STEP = 41.0, 1 / 600                     # length of the drive [s], integration step [s]


def ease(x):
    """Eases from 0 to 1 as x goes from 0 to 1, slow at both ends (smoothstep)."""
    x = np.clip(x, 0., 1.)
    return x * x * (3 - 2 * x)


def keyed(t, keys):
    """The value at time t, eased between the (time, value) keys; before the first and after the last key it holds."""
    if t <= keys[0][0]:
        return keys[0][1]
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        if t <= t1:
            return v0 + (v1 - v0) * float(ease((t - t0) / (t1 - t0)))
    return keys[-1][1]


def heading(psi):
    """The unit vector pointing along heading psi [rad]."""
    return np.array([np.cos(psi), np.sin(psi)])


def left_of(psi):
    """The unit vector pointing to the left of heading psi [rad]."""
    return np.array([-np.sin(psi), np.cos(psi)])


def geometry(I, psi, delta):
    """The model's points for the no-slip point I, heading psi and steering angle delta [rad]: the center G, the
    front virtual wheel F, and the turning center (None when driving straight)."""
    I = np.asarray(I, float)
    G, F = I + E * heading(psi), I + L * heading(psi)
    icr = None if abs(np.tan(delta)) < 1e-4 else I + L / np.tan(delta) * left_of(psi)
    return G, F, icr


def wheel_angle(I, psi, delta, p):
    """The direction [rad] a wheel at point p rolls in: the direction the body moves at p, as it turns about the
    turning center. Each real wheel points this way, so all four roll without slipping."""
    r = np.asarray(p, float) - I
    v = heading(psi) + np.tan(delta) / L * np.array([-r[1], r[0]])
    return float(np.arctan2(v[1], v[0]))


def real_wheels(I, psi):
    """The centers of the four real wheels: front left, front right, rear left, rear right."""
    G = np.asarray(I, float) + E * heading(psi)
    return [G + a * heading(psi) + s * TRACK / 2 * left_of(psi) for a in (AXLE, -AXLE) for s in (1, -1)]


class Motion:
    """The drive: the bicycle model's equations integrated in small steps (STEP) from the steering and speed keys.
    at(t) gives the no-slip point I, heading psi, steering angle delta, speed v and the distance driven so far.
    Checks that the drive stays within the shuttle's limits."""

    def __init__(self):
        self.t = np.arange(0, DURATION + STEP, STEP)
        self.delta = np.radians([keyed(x, DELTA_KEYS) for x in self.t])
        self.v = np.array([keyed(x, SPEED_KEYS) for x in self.t])
        p, psi = [np.zeros(2)], [np.pi / 2]
        for k in range(len(self.t) - 1):
            p.append(p[-1] + STEP * self.v[k] * heading(psi[-1]))
            psi.append(psi[-1] + STEP * self.v[k] / L * np.tan(self.delta[k]))
        self.p, self.psi = np.array(p), np.array(psi)
        self.s = np.r_[0, np.cumsum(STEP * self.v[:-1])]
        rate = np.degrees(np.abs(np.diff(self.delta))).max() / STEP
        accel = np.diff(self.v) / STEP
        assert rate <= MAX_RATE and -MAX_BRAKE <= accel.min() and accel.max() <= MAX_ACCEL \
            and np.degrees(np.abs(self.delta)).max() <= MAX_STEER, (rate, accel.min(), accel.max())

    def index(self, t):
        return min(int(round(t / STEP)), len(self.t) - 1)

    def at(self, t):
        k = self.index(t)
        return self.p[k], self.psi[k], self.delta[k], self.v[k], self.s[k]
