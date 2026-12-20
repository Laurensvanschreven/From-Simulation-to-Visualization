"""How model predictive control (MPC) works, as a loop on a plain grid: the shuttle drives along its path (gray).
Every 0.2 s the MPC predicts the motion ahead over its horizon (orange: the line drawing out, with outlines of the
shuttle where it will be), applies only the first step's steering (the red arrow at the front wheels), and starts
over with a new prediction. The video slows down where the turn starts, so the cycle can be followed, and speeds up
again after. The plans are the shuttle model's own, from the same run as mpc/make.py (record.py).

It reuses the braking example's stage (brake/make.py: the grid, the shuttle, the camera), with the car hidden.

./run.sh mpc/loop.py            ->  mpc/out/mpc_loop.mp4
./run.sh mpc/loop.py 18.6 22    ->  stills at those times of the run [s], mpc/out/loop_<t>s.png"""
import importlib.util
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "brake"))
# brake/make.py and record.py are loaded under their own names, as both folders have files with the same names
spec = importlib.util.spec_from_file_location("brake_make", os.path.join(ROOT, "brake", "make.py"))
bm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bm)
spec = importlib.util.spec_from_file_location("mpc_record", os.path.join(HERE, "record.py"))
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)
plans = mr.plans

T0, T1 = 14.0, 29.0                    # the part of the run shown [s]
SLOW_AT, SLOW_HALF, SLOW = 18.9, .45, .12   # around SLOW_AT [s], for SLOW_HALF either way, play at SLOW x speed
FAST = 1.5                             # elsewhere play this many times as fast
CYCLE, DRAW = .2, .45                  # the MPC's period [s]; a new prediction draws out over this share of it
PLAN, APPLIED, REF = "#e07a1f", "#d9372b", "#9aa0a8"   # the prediction, the steering applied, the path
GHOSTS = (12, 25, 50)                  # the steps of the prediction where an outline of the shuttle is drawn
HALF, AZ, EL, AHEAD = 9.0, -128., 38., 4.5   # the camera: half the picture's height [m], direction and height
                                             # [deg], how far ahead of the shuttle it looks [m]
STEER_SHOW = 2.0                       # the steering arrow shows the wheel angle this many times larger


class Data:
    """The recorded plans moved and turned so the shuttle starts at the origin heading +x at T0, in the form the
    braking stage reads (with the car parked far away)."""
    def __init__(self):
        d = plans()
        i0 = int(np.searchsorted(d["t"], T0))
        o, rot = d["state"][i0, :2].copy(), -d["state"][i0, 2]
        c, s = math.cos(rot), math.sin(rot)
        R = np.array([[c, -s], [s, c]])
        turn = lambda xy: (np.asarray(xy) - o) @ R.T
        self.t = d["t"]
        st = d["state"]
        xy = turn(st[:, :2])
        self.run = {"t": self.t, "x": xy[:, 0], "y": xy[:, 1], "yaw": np.unwrap(st[:, 2]) + rot, "speed": st[:, 3],
                    "ped": np.column_stack([np.full(len(self.t), 1e4), np.full(len(self.t), 1e4),
                                            np.zeros(len(self.t))])}
        self.plan_xy = turn(d["plan"][..., :2])
        self.plan_yaw = d["plan"][..., 3] + rot
        self.steer = d["inputs"][:, 0, 1]
        self.path = turn(d["path"][:, :2])


class Stage(bm.Stage):
    """The braking example's stage, drawing the path, the prediction and the steering instead of the zones."""

    def setup(self, data):
        """Keeps the plans and the path near the start (the part that is seen)."""
        self.data = data
        from shapely.geometry import LineString
        p = data.path
        keep = (np.hypot(*p.T) < 60)
        self.path_line = LineString(p[keep])

    def outline(self, x, y, yaw):
        """The shuttle's outline seen from above, as a thin line, with its point I at (x, y) and heading yaw."""
        from shapely.geometry import box
        from shapely.affinity import rotate, translate
        g = box(-bm.LENGTH_M / 2, -bm.HALF_W, bm.LENGTH_M / 2, bm.HALF_W)
        g = rotate(g, yaw, use_radians=True, origin=(0, 0))
        g = translate(g, x + bm.G_AHEAD * math.cos(yaw), y + bm.G_AHEAD * math.sin(yaw))
        return g.exterior.buffer(.035, join_style="mitre")

    def picture(self, t):
        """The frame at time t as an RGB array."""
        from shapely.geometry import LineString, Point, Polygon
        import colors
        for a in self.moving:
            self.pl.remove_actor(a, render=False)
        self.moving = []
        run, d = self.run, self.data
        G, yaw = run.center(t)
        whole = bm.matrix(yaw, (*G, 0))
        for a in self.body:
            a.user_matrix = whole @ self.tilt.matrix(self.pitch.at(t))
        travelled = float(np.interp(t, d.t, np.r_[0, np.cumsum(np.hypot(*np.diff(np.column_stack([d.run["x"], d.run["y"]]), axis=0).T))]))
        for center, actors in self.wheels:
            m = whole @ bm.matrix(0., (0, 0, 0), travelled / bm.WHEEL_R, center)
            for a in actors:
                a.user_matrix = m
        for a in self.car_body + self.car_wheels:
            a.visibility = False
        self.flat(self.scene.shadow(self.light_parts, (*G, np.degrees(yaw)), bm.SUN), .012, colors.SHADOW, .2)
        # the path the shuttle follows
        self.flat(self.path_line.buffer(.06), .015, REF, .9)
        # the prediction: the newest plan draws out from the shuttle, the one before fades away
        i = int(np.clip(np.searchsorted(d.t, t, side="right") - 1, 0, len(d.t) - 1))
        age = (t - d.t[i]) / CYCLE
        if i > 0:
            old = d.plan_xy[i - 1]
            self.flat(LineString(old).buffer(.05), .018, PLAN, .45 * max(0., 1 - age / DRAW))
        f = min(1., age / DRAW)
        pts = d.plan_xy[i]
        n = max(2, int(round(f * (len(pts) - 1))) + 1)
        self.flat(LineString(pts[:n]).buffer(.07), .02, PLAN, 1.)
        for k in range(0, n, 5):
            self.flat(Point(pts[k]).buffer(.13), .022, PLAN, 1.)
        for k in GHOSTS:
            if k < n:
                self.flat(self.outline(*pts[k], d.plan_yaw[i, k]), .024, PLAN, .8)
        # the steering applied: the first step of the plan, as an arrow from the front wheels
        a = min(1., max(0., (age - DRAW) / .25)) if f >= 1 else 0.
        a = max(a, 1. if i > 0 and age < DRAW else 0.)          # the previous arrow stays until the new plan is
                                                                # drawn
        j = i if f >= 1 else max(i - 1, 0)
        h = np.array([math.cos(yaw), math.sin(yaw)])
        front = G + (bm.FRONT_M - bm.G_AHEAD + .35) * h
        ang = yaw + STEER_SHOW * float(d.steer[j])
        tip = front + 2.6 * np.array([math.cos(ang), math.sin(ang)])
        u = (tip - front) / np.linalg.norm(tip - front)
        nrm = np.array([-u[1], u[0]])
        head = Polygon([tip + .45 * u, tip - .35 * u + .4 * nrm, tip - .35 * u - .4 * nrm])
        self.flat(LineString([front, tip]).buffer(.09).union(head), .03, APPLIED, a)
        # the camera follows the shuttle and turns with it, smoothed
        ts = np.linspace(max(t - bm.FOLLOW, 0), t, 12)
        c = np.mean([run.center(x)[0] for x in ts], axis=0) + AHEAD * h
        focal = np.array([c[0], c[1], .6])
        heading = np.mean([run.center(x)[1] for x in np.linspace(max(t - 1.5, 0), t, 12)])
        az, e = math.radians(AZ) + heading, math.radians(EL)
        eye = 120 * np.array([math.cos(az) * math.cos(e), math.sin(az) * math.cos(e), math.sin(e)])
        self.pl.camera_position = [focal + eye, focal, (0, 0, 1)]
        self.pl.camera.parallel_scale = HALF
        self.pl.camera.clipping_range = (20, 260)
        self.pl.render()
        return self.pl.screenshot(None, return_img=True)[..., :3]


def render(job):
    """Renders some frames, with a small "MPC" label, as PNG files into `folder` (None: stills into mpc/out/); runs
    in its own process."""
    folder, frames = job
    from PIL import Image, ImageDraw, ImageFont
    bm.AZ, bm.EL = AZ, EL
    data = Data()
    stage = Stage(bm.Run(data.run))
    stage.setup(data)
    font = ImageFont.load_default(size=40)
    for i, t in frames:
        img = Image.fromarray(stage.picture(t))
        ImageDraw.Draw(img).text((64, 52), "MPC", fill="#6b7079", font=font)
        img.save(f"{folder}/{i:05d}.png" if folder else f"{HERE}/out/loop_{t:g}s.png", compress_level=6)


def timeline():
    """The run time [s] of every frame of the video: slow around SLOW_AT, FAST elsewhere, eased between."""
    t, out = T0, []
    while t < T1:
        out.append(t)
        w = np.clip((abs(t - SLOW_AT) - SLOW_HALF) / .5, 0, 1)        # 0 in the slow part, 1 away from it
        w = 3 * w * w - 2 * w ** 3
        t += (SLOW + (FAST - SLOW) * w) / bm.FPS
    return out


def main():
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    if len(sys.argv) > 1:
        render((None, [(0, float(t)) for t in sys.argv[1:]]))
        return
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    frames = list(enumerate(timeline()))
    n = min(6, os.cpu_count() or 1)
    out = f"{HERE}/out/mpc_loop.mp4"
    with tempfile.TemporaryDirectory() as folder:
        with ProcessPoolExecutor(n, mp_context=get_context("spawn")) as pool:
            list(pool.map(render, [(folder, frames[k::n]) for k in range(n)]))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(bm.FPS), "-i", f"{folder}/%05d.png",
                        "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709",
                        "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                        "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", out], check=True)
    print(out, len(frames), "frames", f"{len(frames) / bm.FPS:.1f} s")


if __name__ == "__main__":
    main()
