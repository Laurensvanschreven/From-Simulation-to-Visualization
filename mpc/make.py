"""The MPC animation, as two halves side by side: on the left the plan as a diagram (diagram.py), on the right the
3D scene of the intersection with the same plan drawn on the road. The shuttle model's MPC drives a right turn
(record.py); every plan shown is the one it actually made at that moment.

The right half is an ordinary scene (view.py) whose subject track is replaced by the simulated drive, with the plan
added to every frame as flat marks on the road. This is how to put your own data on top of a scene.

./run.sh mpc/make.py              ->  mpc/out/mpc.mp4
./run.sh mpc/make.py 16 23        ->  stills, mpc/out/frame_<t>s.png"""
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from types import SimpleNamespace

import numpy as np

from record import HERE, plans as recorded

START, END, FPS = 13.0, 30.5, 30     # the part of the drive shown [s], frames per second
SCENE = "mpc_intersection"           # the intersection scene with its block longer to the north, to show the approach
DOT_R, LINE_W, Z = .13, .06, .035    # the plan on the road: radius of its dots, width of its line, height [m]
DIVIDER = "#e1e4e8"                  # the line between the two halves


class Scene3D:
    """The right half: the scene with the simulated shuttle and its plan on the road."""

    def __init__(self, plans):
        import scenes
        from view import View
        self.plans = plans
        scenes.SCENES[SCENE] = dict(scenes.SCENES["intersection"], block=(740., 791., 1653., 1702.))
        v = self.v = View(SCENE, size=(960, 1080))
        s = plans.state
        # the simulated drive replaces the recorded one; the scene expects the shuttle's center G, the model gives I
        g = s[:, :2] + .833 * np.column_stack([np.cos(s[:, 2]), np.sin(s[:, 2])])
        v.tracks[0] = SimpleNamespace(t=plans.t, x=g[:, 0], y=g[:, 1], yaw=s[:, 2], speed=s[:, 3])

    def picture(self, t):
        """The right half at time t as an RGB array."""
        import scene
        from shapely.geometry import LineString, MultiPoint, box
        from diagram import PLAN, REF
        v = self.v
        v.draw(t)
        b = v.bounds(t)
        area = box(b[0], b[2], b[1], b[3]).buffer(-.05)
        shift = (-(b[0] + b[1]) / 2, -(b[2] + b[3]) / 2, 0)
        plan = self.plans.plan[self.plans.index(t)]
        marks = [(LineString(self.plans.path[:, :2]).buffer(.035), REF, .8),           # the reference path
                 (LineString(plan[:, :2]).buffer(LINE_W / 2), PLAN, .55),             # the plan
                 (MultiPoint(plan[1:, :2]).buffer(DOT_R, quad_segs=6), PLAN, 1.)]     # its states x_1 ... x_N
        for shape, color, opacity in marks:
            m = scene.flat(shape.intersection(area), Z)
            if m is not None:
                v.moving.append(v.pl.add_mesh(m.translate(shift), color=color, opacity=opacity, lighting=False,
                                              render=False, reset_camera=False))
        v.pl.render()
        return v.pl.screenshot(None, return_img=True)[..., :3]


def side_by_side(left, right):
    """The two halves as one image, with a thin dividing line."""
    img = np.concatenate([left, right], axis=1)
    img[:, left.shape[1] - 1:left.shape[1] + 1] = [int(DIVIDER[i:i + 2], 16) for i in (1, 3, 5)]
    return img


def render(job):
    """Renders some frames as PNG files into `folder` (None: stills into mpc/out/); runs in its own process."""
    folder, frames = job
    from PIL import Image
    import diagram
    plans = diagram.Plans(recorded())
    right = Scene3D(plans)
    for i, t in frames:
        img = side_by_side(diagram.picture(plans, t), right.picture(t))
        Image.fromarray(img).save(f"{folder}/{i:05d}.png" if folder else f"{HERE}/out/frame_{t:g}s.png",
                                  compress_level=1)


def main():
    os.makedirs(f"{HERE}/out", exist_ok=True)
    recorded()                                          # simulate once, before the parallel processes start
    if len(sys.argv) > 1:
        render((None, [(0, float(t)) for t in sys.argv[1:]]))
        return
    frames = list(enumerate(np.arange(START, END, 1 / FPS)))
    n = min(6, os.cpu_count() or 1)
    out = f"{HERE}/out/mpc.mp4"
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
