"""Road users: where each one goes (a Track) and what it looks like (a Model).

A scene shows any number of road users. A Track is positions over time in map coordinates; a Model is the 3D parts
that stand for the road user. Where a track comes from does not matter: a recording, a simulation or a list of points
made by hand. Tracks are read here from CSV files (read_csv, for any source) or from the JRC recordings (jrc).

To add a kind of road user, write a function that returns a Model and add it to MODELS; box() is the simplest example.
To show a model from a file instead, give a road user an OBJ file (from_obj)."""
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
    """A road user's motion: arrays of the same length with the time t [s], position x, y [m, map coordinates],
    heading yaw [rad, counterclockwise from east] and speed [m/s]."""
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    speed: np.ndarray


def track_from_points(t, x, y, yaw=None, speed=None, still=.3):
    """A Track from positions over time. A missing speed is computed from the distance between the positions, a
    missing yaw from the direction of motion. While the road user is slower than `still` [m/s] the yaw is held from
    when it last moved, because the direction of very small steps is mostly measurement noise."""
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
    """What a road user looks like and how it moves on screen.

    Parts are (mesh, color) pairs of a model looking to +x, with its origin on the ground at the point the track
    follows; units are meters. With color None the mesh carries its own colors (an "rgb" array).

    body        parts that pitch when braking and accelerating (see tilt.py)
    wheels      parts that stay level on the road
    pose        optional: a function (track, t) -> mesh that builds the body anew for every frame, for models that
                change shape, such as a walking pedestrian
    room        how far the model reaches from its origin [m]; it shrinks away before this reaches the edge of the
                visible block of road, and grows in after it comes in
    rear        where its tyre trails are drawn: (x of the rear axle, distance of the wheels from the middle,
                trail width) [m]; None for no trails
    roof        its height [m]; the marker above the subject floats above this
    trail       the color of its tyre trails
    turn_still  hold the heading while standing still (for recordings of pedestrians, whose heading is noise then)
    shade       optional: the parts its shadow is cast from, if not body + wheels"""
    body: list = field(default_factory=list)
    wheels: list = field(default_factory=list)
    pose: Callable | None = None
    room: float = 1.
    rear: tuple | None = None
    roof: float = 1.8
    trail: str = colors.TRAILS[1]
    turn_still: bool = False
    shade: list | None = None

    @property
    def parts(self):
        """All its parts: body and wheels."""
        return self.body + self.wheels


@dataclass
class RoadUser:
    """One road user in a scene: its track, its model, and its kind (a key of MODELS)."""
    track: Track
    model: Model
    kind: str = "car"


# ---- the models: each function takes the road user's length and width [m] and returns a Model ------------------

SHUTTLE_WHEEL_PARTS = 8                  # vehicles.shuttle() ends with its four wheels, each made of 8 parts
                                         # (tyre, rim, hub and five spokes)


def shuttle(length=4.75, width=2.0):
    """The EZ10 shuttle; its size is fixed (the arguments are not used)."""
    parts = vehicles.shuttle()
    return Model(body=parts[:-4 * SHUTTLE_WHEEL_PARTS], wheels=parts[-4 * SHUTTLE_WHEEL_PARTS:], room=2.3,
                 rear=(-1.40, .84, .20), roof=2.80, trail=colors.TRAILS[0])


def car(length=5.33, width=1.85):
    """The pickup; its shape is fixed, the length only sets how much room it takes."""
    parts = vehicles.pickup()
    body, wheels = tilt.split_wheels(parts, colors.TYRE)
    return Model(body=body, wheels=wheels, room=length / 2 + .2, rear=(-1.42, .80, .24), roof=1.84, shade=parts)


def cyclist(length=1.8, width=.6):
    """A rider on a bicycle; it does not pitch."""
    return Model(wheels=vehicles.cyclist(), room=length / 2 + .2, rear=(-1.42, .80, .24), roof=1.8)


def pedestrian(length=.5, width=.5):
    """A walking child, rebuilt every frame: arms and legs swing with the distance walked, more as it walks faster."""
    walked = {}

    def pose(tr, t):
        if id(tr) not in walked:            # distance walked by each moment, counted only while walking
            step = np.hypot(np.diff(tr.x), np.diff(tr.y)) * (tr.speed[1:] > .3)
            walked[id(tr)] = np.r_[0, np.cumsum(step)]
        v = float(np.interp(t, tr.t, tr.speed)) * 3.6     # [km/h]; at 4 km/h and more the swing is full
        return vehicles.child(np.interp(t, tr.t, walked[id(tr)]), min(v / 4, 1))
    return Model(pose=pose, room=.5, roof=1.2, turn_still=True)


def box(length=4.5, width=1.8, height=1.5, color=colors.CAR):
    """The simplest model: a colored block of the road user's size. A template for new kinds of road users."""
    from shapely.geometry import box as rect
    return Model(body=[(scene.prism(rect(-length / 2, -width / 2, length / 2, width / 2), .3, height), color)],
                 room=length / 2 + .2, roof=height)


def from_obj(path):
    """A model from an OBJ file with its MTL colors, such as the files in assets/models/ or your own. The file is in
    meters, y up, looking to +x, with the origin on the ground at the point the track follows. It is shown as one
    piece: it does not pitch and leaves no tyre trails."""
    import props
    m = props.read_obj(path)
    x0, x1, _, _, _, z1 = m.bounds
    return Model(body=[(m, None)], room=max(-x0, x1) + .2, roof=z1)


# the kinds of road users, by name; "vehicle" is the name the JRC data uses for cars
MODELS = {"shuttle": shuttle, "car": car, "vehicle": car, "cyclist": cyclist, "pedestrian": pedestrian, "box": box}


def road_user(track, kind="car", length=None, width=None, model=None):
    """A RoadUser on `track` with the model of its kind, made for its length and width [m] if given.
    model: an OBJ file to show instead of the kind's own model."""
    if model:
        return RoadUser(track, from_obj(model), kind)
    size = {k: v for k, v in (("length", length), ("width", width)) if v is not None}
    return RoadUser(track, MODELS[kind](**size), kind)


# ---- reading and writing tracks -------------------------------------------------------------------------------

def read_csv(path, kind="car", length=None, width=None, model=None):
    """A road user from a CSV file with a header row and the columns t [s], x, y [m, map coordinates], and if known
    yaw [rad] and speed [m/s]; other columns are ignored. kind, length, width and model as in road_user()."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    col = {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k in ("t", "x", "y", "yaw", "speed")}
    return road_user(track_from_points(**col), kind, length, width, model)


def write_csv(path, track):
    """Writes a Track to a CSV file that read_csv reads back."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("t", "x", "y", "yaw", "speed"))
        w.writerows(zip(*(np.round(a, 4) for a in (track.t, track.x, track.y, track.yaw, track.speed))))


def jrc(run):
    """The road users of a JRC recording, the shuttle first: run is its name, such as "cut_in/cut_in_087". Loaded
    through the shuttle model's code, in its map coordinates."""
    from shuttle_sim.world.scenario import load_scenario, split_of
    sc = load_scenario(run, split_of(run))
    return [road_user(sc.recorded_ego, "shuttle")] + \
        [road_user(a.track, a.kind, a.length_m, a.width_m) for a in sc.agents]
