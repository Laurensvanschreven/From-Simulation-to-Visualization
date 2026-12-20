"""The braking example: how the shuttle's safety zones work, shown on a plain grid.

    ./run.sh brake/make.py              ->  brake/out/brake.mp4
    ./run.sh brake/make.py 5 6.2 7 9    ->  stills at those times [s], brake/out/frame_<t>s.png

The shuttle speeds up to cruise and a car pulls out from the right and crosses (simulated in record.py). Two zones
lie on the ground ahead of the shuttle and grow with its speed: the outer area (amber), which makes it slow down when
someone is inside, and the safety corridor (red), which makes it brake hard to a standstill. A zone lights up while
someone is in it. A speedometer (gauge.py) shows the shuttle's speed. The speed-up plays fast, the braking in real
time.

Unlike the scenes, this needs no map: the ground is a grid, and the vehicles are moved directly by setting each
part's transform (matrix) per frame instead of rebuilding them."""
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from types import SimpleNamespace

import numpy as np

from record import HERE, recorded

FPS = 30
FAST, REAL_FROM, EASE_S = 3.5, 12.6, 1.2      # until REAL_FROM [s] the run plays FAST times as fast; the change to
                                               # real time is eased over EASE_S [s]
TAIL_S = 1.2                                   # the video ends this long after the shuttle stands still [s]
SIZE = (1920, 1080)                           # the video [px]
HALF = 7.4                                    # the map distance from the middle of the picture to its top edge [m]
AZ, EL = -146., 33.                           # the camera: from behind and to the right of the shuttle [deg]
AHEAD = 6.5                                   # the camera looks this far ahead of the shuttle [m]
FOLLOW = .8                                   # and follows it smoothed over this many seconds
SUN = np.array([.45, -.55, 1.0])              # the direction toward the sun
GROUND, GRID_COLOR, GRID = "#f3f4f6", "#dcdfe4", 2.0    # ground and grid colors, grid spacing [m]
HALF_W, LENGTH_M, G_AHEAD = 1.892 / 2, 4.05, .833       # the shuttle's half width and length; distance from its
                                                        # reference point I forward to its center G [m]
FRONT_M = G_AHEAD + LENGTH_M / 2                        # distance from I to the front bumper [m]
OUTER, CORRIDOR = "#f2a516", "#e0352b"                  # the zones' colors
IDLE, LIT, EDGE, EDGE_W = .14, .5, .95, .05   # a zone's opacity when empty and when lit, its edge's opacity and
                                               # width [m]
GLOW_S = .2                                    # a zone lights up and dims over this many seconds
WHEEL_R, WHEEL_PARTS = .31, 8                  # the shuttle's wheel radius [m]; meshes per wheel
DIAL, DIAL_MARGIN = 330, 56                    # the speedometer's size and its distance from the bottom right [px]


def matrix(rot_z=0., at=(0, 0, 0), spin_y=0., about=(0, 0, 0)):
    """A 4x4 transform: first spin by spin_y [rad] about the y axis (a wheel rolling), then turn by rot_z [rad] about
    the z axis (the heading), both through the point `about`, then move to `at`."""
    cy, sy, cz, sz = np.cos(spin_y), np.sin(spin_y), np.cos(rot_z), np.sin(rot_z)
    m = np.eye(4)
    m[:3, :3] = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    m[:3, 3] = np.asarray(at) + np.asarray(about) - m[:3, :3] @ np.asarray(about)
    return m


class Run:
    """The simulated run (record.py), read at any time t by interpolating between control steps."""

    def __init__(self, d):
        self.d = d

    def at(self, key, t):
        """The value of `key` at time t."""
        return float(np.interp(t, self.d["t"], self.d[key].astype(float)))

    def glow(self, key, t):
        """How lit a zone is at time t, from 0 to 1: lit while `key` says someone is in it, fading in and out over
        GLOW_S."""
        on = self.d[key].astype(float)
        k = np.linspace(-GLOW_S, GLOW_S, 9)
        return float(np.max(np.interp(t + k, self.d["t"], on) * (1 - np.abs(k) / GLOW_S) ** .5))

    def center(self, t):
        """The shuttle's center G (its point I moved forward by G_AHEAD) and heading at time t."""
        x, y, yaw = (self.at(k, t) for k in ("x", "y", "yaw"))
        return np.array([x + G_AHEAD * np.cos(yaw), y + G_AHEAD * np.sin(yaw)]), yaw

    def ped(self, t):
        """The car at time t: (x, y, speed)."""
        return np.array([np.interp(t, self.d["t"], self.d["ped"][:, k]) for k in range(3)])


class Stage:
    """The 3D picture: the grid, the shuttle and the car are built once; picture(t) moves them and draws the zones."""

    def __init__(self, run):
        import pyvista as pv
        from shapely.geometry import LineString, MultiLineString, box
        import colors
        import scene
        import tilt
        import vehicles
        self.run, self.scene, self.pv, self.vehicles = run, scene, pv, vehicles
        pl = self.pl = pv.Plotter(off_screen=True, window_size=SIZE, lighting="none")
        pl.set_background("white")
        a, e = np.radians(AZ), np.radians(EL)
        self.eye = 120 * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
        for direction, power in ((SUN, .85), (self.eye, .32)):
            light = pv.Light(light_type="scene light", intensity=power)
            light.position, light.focal_point = direction, (0, 0, 0)
            light.positional = False
            pl.add_light(light)
        lo, hi = (-40, -40), (120, 40)
        pl.add_mesh(scene.flat(box(*lo, *hi), -.01), color=GROUND, ambient=.55, diffuse=.5)
        lines = [LineString([(x, lo[1]), (x, hi[1])]) for x in np.arange(lo[0], hi[0], GRID)]
        lines += [LineString([(lo[0], y), (hi[0], y)]) for y in np.arange(lo[1], hi[1], GRID)]
        pl.add_mesh(scene.flat(MultiLineString(lines).buffer(.025, cap_style="flat"), 0.), color=GRID_COLOR,
                    lighting=False)
        parts = vehicles.shuttle()
        body, wheels = parts[:-4 * WHEEL_PARTS], parts[-4 * WHEEL_PARTS:]
        self.light_parts = scene.light_meshes(parts)
        self.body = [self.add(m, c) for m, c in body]
        self.wheels = []
        for k in range(4):
            group = wheels[k * WHEEL_PARTS:(k + 1) * WHEEL_PARTS]
            self.wheels.append((np.asarray(group[0][0].center), [self.add(m, c) for m, c in group]))
        self.pitch = tilt.Pitch(SimpleNamespace(t=run.d["t"], speed=run.d["speed"]))
        car = vehicles.pickup()
        self.car_light = scene.light_meshes(car)
        car_body, car_wheels = tilt.split_wheels(car, colors.TYRE)
        self.car_body = [self.add(m, c) for m, c in car_body]
        self.car_wheels = [self.add(m, c) for m, c in car_wheels]
        self.car_pitch = tilt.Pitch(SimpleNamespace(t=run.d["t"], speed=run.d["ped"][:, 2]))
        self.tilt = tilt
        self.moving = []
        pl.enable_parallel_projection()
        pl.enable_anti_aliasing("ssaa")

    def add(self, mesh, color):
        """Adds a mesh in one color, or in its own "rgb" colors if color is None; returns the actor."""
        kw = dict(scalars="rgb", rgb=True, smooth_shading=True) if color is None else dict(color=color)
        return self.pl.add_mesh(mesh, ambient=.30, diffuse=.78, specular=.12, specular_power=20, render=False,
                                reset_camera=False, **kw)

    def flat(self, shape, z, color, opacity=1.):
        """Draws a flat shape on the ground at height z for this frame only."""
        m = self.scene.flat(shape, z)
        if m is not None:
            self.moving.append(self.pl.add_mesh(m, color=color, opacity=opacity, lighting=False, render=False,
                                                reset_camera=False))

    def picture(self, t):
        """The frame at time t as an RGB array."""
        from shapely.geometry import box
        import colors
        for a in self.moving:
            self.pl.remove_actor(a, render=False)
        self.moving = []
        run = self.run
        G, yaw = run.center(t)
        whole = matrix(yaw, (*G, 0))                    # the shuttle: body pitched by braking, wheels rolling
        for a in self.body:
            a.user_matrix = whole @ self.tilt.matrix(self.pitch.at(t))
        x_ref = run.at("x", t)
        for center, actors in self.wheels:
            m = whole @ matrix(0., (0, 0, 0), x_ref / WHEEL_R, center)
            for a in actors:
                a.user_matrix = m
        px, py, pace = run.ped(t)                       # the car, driving along +y
        car = matrix(np.pi / 2, (px, py, 0))
        for a in self.car_wheels:
            a.user_matrix = car
        for a in self.car_body:
            a.user_matrix = car @ self.tilt.matrix(self.car_pitch.at(t))
        shade = self.scene.unary_union([self.scene.shadow(self.light_parts, (*G, np.degrees(yaw)), SUN),
                                        self.scene.shadow(self.car_light, (px, py, 90.), SUN)])
        self.flat(shade, .012, colors.SHADOW, .2)
        # the two zones as rectangles straight ahead of the shuttle (the road is straight), each lit while occupied
        front = x_ref + FRONT_M
        beside_c, beside_o = run.d["beside"]
        zones = [(box(front - float(run.d["behind"]), -HALF_W - beside_o, front + run.at("outer", t), HALF_W + beside_o),
                  OUTER, run.glow("in_outer", t), .02),
                 (box(front - LENGTH_M, -HALF_W - beside_c, front + run.at("corridor", t), HALF_W + beside_c),
                  CORRIDOR, max(run.glow("in_corridor", t), run.glow("emergency", t)), .026)]
        for shape, color, lit, z in zones:
            self.flat(shape, z, color, IDLE + (LIT - IDLE) * lit)
            self.flat(shape.exterior.buffer(EDGE_W / 2, cap_style="flat", join_style="mitre"), z + .003, color, EDGE)
        ts = np.linspace(max(t - FOLLOW, 0), t, 12)     # the camera follows the shuttle, smoothed
        c = np.mean([run.center(x)[0] for x in ts], axis=0) + np.array([AHEAD, 0])
        focal = np.array([c[0], c[1], .6])
        self.pl.camera_position = [focal + self.eye, focal, (0, 0, 1)]
        self.pl.camera.parallel_scale = HALF
        self.pl.camera.clipping_range = (20, 260)
        self.pl.render()
        return self.pl.screenshot(None, return_img=True)[..., :3]


def render(job):
    """Renders some frames, with the speedometer, as PNG files into `folder` (None: stills into brake/out/); runs
    in its own process."""
    folder, frames = job
    from PIL import Image
    from gauge import dial
    run = Run(recorded())
    stage = Stage(run)
    for i, t in frames:
        img = Image.fromarray(stage.picture(t))
        img.paste(g := dial(run.at("speed", t) * 3.6, DIAL), (SIZE[0] - DIAL - DIAL_MARGIN, SIZE[1] - DIAL - DIAL_MARGIN), g)
        img.save(f"{folder}/{i:05d}.png" if folder else f"{HERE}/out/frame_{t:g}s.png",
                                               compress_level=1)


def timeline(d):
    """The run time [s] of every frame of the video: fast through the speed-up, real time from REAL_FROM, eased
    between, until TAIL_S after the shuttle stands still."""
    stop = d["t"][np.flatnonzero(d["speed"] < .02)[0]]
    t, out = 0.0, []
    while t < stop + TAIL_S:
        out.append(t)
        w = np.clip((REAL_FROM - t) / EASE_S, 0, 1)
        t += (1 + (FAST - 1) * (3 * w * w - 2 * w ** 3)) / FPS
    return out


def main():
    os.makedirs(f"{HERE}/out", exist_ok=True)
    recorded()                                          # simulate once, before the parallel processes start
    if len(sys.argv) > 1:
        render((None, [(0, float(t)) for t in sys.argv[1:]]))
        return
    frames = list(enumerate(timeline(recorded())))
    n = min(6, os.cpu_count() or 1)
    out = f"{HERE}/out/brake.mp4"
    with tempfile.TemporaryDirectory() as folder:
        with ProcessPoolExecutor(n, mp_context=get_context("spawn")) as pool:
            list(pool.map(render, [(folder, frames[k::n]) for k in range(n)]))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{folder}/%05d.png",
                        "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709",
                        "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                        "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", out], check=True)
    print(out, len(frames), "frames")


if __name__ == "__main__":
    main()
