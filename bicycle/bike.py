"""Shared by the bicycle-model animation: the shuttle's dimensions (the model's parameters, Table IX), colors,
the geometry of the model, and the example run driven by the model."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))         # the presentation's modules (scene, view, ...)

SIZE, FPS = (1920, 1080), 30
L, E = 2.80, 0.833                 # wheelbase; the no-slip point I this far behind the center G [m]
LENGTH, WIDTH = 4.05, 1.892
AXLE, TRACK = 1.40, 1.672          # real axles this far before and behind G; between left and right wheels (3D model)
WHEEL = (.62, .24)                 # a wheel from above [m]

INK = "#1d1f24"
GHOST = "#a9adb5"                  # the real wheels and body outline
BODY = "#f1f2f4"
GLASS = "#cfd6dc"
STEER = "#d9472b"                  # delta and everything it turns
TURN = "#2f62b8"                   # the turning center and its radius
PATH = "#2f62b8"

MAX_STEER, MAX_RATE, MAX_ACCEL, MAX_BRAKE = 29.2, 10.3, .57, 4.40   # the model's limits (Table IX) [deg, deg/s, m/s2]
# the drive [s, deg] and [s, m/s], eased, within the limits above: a left turn that turns straight into a right
# turn and back into a left turn: the turning center runs away to one side and comes back from the other
DELTA_KEYS = [(2, 0), (6.5, 28), (10, 28), (18.5, -28), (22, -28), (30.5, 28), (33, 28), (37.5, 0)]
SPEED_KEYS = [(0, 0), (5, 1.8), (37, 1.8), (40, 0)]
DURATION, STEP = 41.0, 1 / 600


def ease(x):
    x = np.clip(x, 0., 1.)
    return x * x * (3 - 2 * x)


def keyed(t, keys):
    """A value eased between (time, value) keys."""
    if t <= keys[0][0]:
        return keys[0][1]
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        if t <= t1:
            return v0 + (v1 - v0) * float(ease((t - t0) / (t1 - t0)))
    return keys[-1][1]


def heading(psi):
    return np.array([np.cos(psi), np.sin(psi)])


def left_of(psi):
    return np.array([-np.sin(psi), np.cos(psi)])


def geometry(I, psi, delta):
    """The model's points: G, the front virtual wheel F, and the turning center (None when driving straight)."""
    I = np.asarray(I, float)
    G, F = I + E * heading(psi), I + L * heading(psi)
    icr = None if abs(np.tan(delta)) < 1e-4 else I + L / np.tan(delta) * left_of(psi)
    return G, F, icr


def wheel_angle(I, psi, delta, p):
    """Direction a wheel at p rolls in: the rigid body's velocity there, the no-slip point I moving straight ahead."""
    r = np.asarray(p, float) - I
    v = heading(psi) + np.tan(delta) / L * np.array([-r[1], r[0]])
    return float(np.arctan2(v[1], v[0]))


def real_wheels(I, psi):
    """The four real wheels' centers: front left, front right, rear left, rear right."""
    G = np.asarray(I, float) + E * heading(psi)
    return [G + a * heading(psi) + s * TRACK / 2 * left_of(psi) for a in (AXLE, -AXLE) for s in (1, -1)]


class Motion:
    """The drive, Eq. (1) integrated finely: at(t) gives I, psi, delta, v and the distance so far."""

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
