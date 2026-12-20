"""Road users: where each one drives (a Track) and what it looks like (a Model).

A scene shows any number of road users. Each one is a Track, positions over time in map coordinates, and a Model,
the 3D parts that stand for it. Where the tracks come from does not matter: a recording, a simulation, a hand-made
list of points. Two ways in are here: read_csv (any source) and jrc (the JRC shuttle recordings, via the shuttle
code). A new kind of road user is a new entry in MODELS."""
import csv
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

import colors
import scene
import tilt
import vehicles


@dataclass
class Track:
    """t [s], x, y [map m], yaw [rad, from east, counterclockwise], speed [m/s]: arrays of the same length."""
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    speed: np.ndarray


def track_from_points(t, x, y, yaw=None, speed=None, still=.3):
    """A Track from positions alone: speed from the steps between them, yaw from the direction of motion
    (kept while slower than `still` [m/s], where the direction of tiny steps means nothing)."""
    t, x, y = (np.asarray(a, float) for a in (t, x, y))
    if speed is None:
        speed = np.hypot(np.gradient(x, t), np.gradient(y, t))
    if yaw is None:
        yaw = np.arctan2(np.gradient(y, t), np.gradient(x, t))
        moving = speed > still
        if moving.any():
            yaw = np.interp(t, t[moving], np.unwrap(yaw[moving]))
    return Track(t, x, y, np.asarray(yaw, float), np.asarray(speed, float))


@dataclass
class Model:
    """What a road user looks like. All parts are (mesh, color) looking to +x, the origin on the ground at the point
    the track follows. color None: the mesh carries its own colors ("rgb").
    body: the parts that pitch when braking and accelerating (tilt.py); wheels: the parts that stay on the road.
    pose: a body built anew every frame instead, from (track, t), e.g. a pedestrian's swinging legs.
    room: half its length plus a margin [m], for popping up at the edge of the block.
    rear: (rear axle, wheel's distance from the middle, trail width) [m], where its trails are drawn; None: no trails.
    roof: its height [m], for the marker above it. turn_still: the yaw of a standing road user is that of its last
    move (a recorded heading of something standing means nothing)."""
    body: list = field(default_factory=list)
    wheels: list = field(default_factory=list)
    pose: Callable | None = None
    room: float = 1.
    rear: tuple | None = None
    roof: float = 1.8
    trail: str = colors.TRAILS[1]
    turn_still: bool = False
    shade: list | None = None            # the parts its shadow is cast from, if not body + wheels

    @property
    def parts(self):
        return self.body + self.wheels


@dataclass
class RoadUser:
    track: Track
    model: Model
    kind: str = "car"


# ---- the models: each takes the road user's length and width [m] -----------------------------------------------

SHUTTLE_WHEEL_PARTS = 8                  # vehicles.shuttle: tyre, rim, hub, five spokes per wheel, last


def shuttle(length=4.75, width=2.0):
    parts = vehicles.shuttle()
    return Model(body=parts[:-4 * SHUTTLE_WHEEL_PARTS], wheels=parts[-4 * SHUTTLE_WHEEL_PARTS:], room=2.3,
                 rear=(-1.40, .84, .20), roof=2.80, trail=colors.TRAILS[0])


def car(length=5.33, width=1.85):
    parts = vehicles.pickup()
    body, wheels = tilt.split_wheels(parts, colors.TYRE)
    return Model(body=body, wheels=wheels, room=length / 2 + .2, rear=(-1.42, .80, .24), roof=1.84, shade=parts)


def cyclist(length=1.8, width=.6):
    return Model(wheels=vehicles.cyclist(), room=length / 2 + .2, rear=(-1.42, .80, .24), roof=1.8)


def pedestrian(length=.5, width=.5):
    walked = {}

    def pose(tr, t):
        if id(tr) not in walked:            # distance walked so far, only while walking, for the swing of the legs
            step = np.hypot(np.diff(tr.x), np.diff(tr.y)) * (tr.speed[1:] > .3)
            walked[id(tr)] = np.r_[0, np.cumsum(step)]
        v = float(np.interp(t, tr.t, tr.speed)) * 3.6
        return vehicles.child(np.interp(t, tr.t, walked[id(tr)]), min(v / 4, 1))
    return Model(pose=pose, room=.5, roof=1.2, turn_still=True)


def box(length=4.5, width=1.8, height=1.5, color=colors.CAR):
    """The simplest model: a block of the road user's size. Start here for a new kind of road user."""
    from shapely.geometry import box as rect
    return Model(body=[(scene.prism(rect(-length / 2, -width / 2, length / 2, width / 2), .3, height), color)],
                 room=length / 2 + .2, roof=height)


MODELS = {"shuttle": shuttle, "car": car, "vehicle": car, "cyclist": cyclist, "pedestrian": pedestrian, "box": box}


def road_user(track, kind="car", length=None, width=None):
    size = {k: v for k, v in (("length", length), ("width", width)) if v is not None}
    return RoadUser(track, MODELS[kind](**size), kind)


# ---- where tracks come from ----------------------------------------------------------------------------------

def read_csv(path, kind="car", length=None, width=None):
    """A road user from a CSV file with a header: t, x, y, and if known yaw [rad] and speed [m/s]."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    col = {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k in ("t", "x", "y", "yaw", "speed")}
    return road_user(track_from_points(**col), kind, length, width)


def write_csv(path, track):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("t", "x", "y", "yaw", "speed"))
        w.writerows(zip(*(np.round(a, 4) for a in (track.t, track.x, track.y, track.yaw, track.speed))))


def jrc(run):
    """The shuttle and the other road users of a JRC recording, in the shuttle code's map coordinates."""
    from shuttle_sim.world.scenario import load_scenario, split_of
    sc = load_scenario(run, split_of(run))
    return [road_user(sc.recorded_ego, "shuttle")] + \
        [road_user(a.track, a.kind, a.length_m, a.width_m) for a in sc.agents]
