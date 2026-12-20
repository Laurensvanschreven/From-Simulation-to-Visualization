"""Simulation against reality, in one scene: a recorded run as the shuttle model drives it (the solid shuttle) and as
the real shuttle drove it (a see-through blue ghost), with a legend.

    ./run.sh compare/make.py                               ->  compare/out/compare.mp4 (the pedestrian crossing)
    SCENARIO="paper cut-in" ./run.sh compare/make.py       ->  compare/out/compare_paper_cut-in.mp4
    ./run.sh compare/make.py 18 20.5                       ->  stills at those times [s], compare/out/still_*.png

The model drives the run as in the shuttle model's own simulation; its track replaces the recorded one as the scene's
subject, and the recorded shuttle is added as the ghost. If the model hits the other road user, that road user turns
into a ghost too from then on (in reality it went on), and a gray puddle grows where it was hit. The camera follows
the action as the examples of grid_anim.py do. The other SCENARIOS are runs where the model and the real shuttle
agree closely, the examples of the shuttle model's paper."""
import math
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import grid_anim as ga  # noqa: E402


def ease(u):
    """Eases from 0 to 1 as u goes from 0 to 1, slow at both ends (smoothstep)."""
    return u * u * (3 - 2 * u)

# per scenario: (its run, or None for the one grid.py picked; the start and end of the clip [s of the recording]; how
# much closer the camera comes than in the grid tile; how far the camera is turned from the tile's side [deg])
SCENARIOS = {"pedestrian crossing": (None, 15.5, 26.0, 2.6, 200.),
             "paper junction": ("intersection_yield_arriving_vehicle_left/yield_arriving_vehicle_left_073", 9., 45.,
                                1.3, 0.),
             "paper car following": ("vehicle_following_emergency_brake/vehicle_following_eb_019", 22., 36.9, 1.5, 0.),
             "paper cut-in": ("cut_in/cut_in_062", 8., 17.7, 1.4, 0.),
             "paper cyclist following": ("cyclist_following/cyclist_following_042", 20., 42.3, 1.5, 0.)}
KIND = os.environ.get("SCENARIO", "pedestrian crossing")   # the scenario to render
RUN, START, END, CLOSER, TURN = SCENARIOS[KIND]
TURN = float(os.environ.get("TURN", TURN))   # the camera's turn can be tried out without editing the file
FPS = 30
SLOW = (19.0, 21.2, 1.)                   # slow motion between these times [s] at this speed; 1: real time
G_AHEAD = .833                            # distance from the model's reference point I forward to the center G,
                                          # where the recording's positions are [m]
GHOST, BLOOD, SHINE = "#4f8fe8", "#6b6f76", "#9a9ea5"   # the ghosts; the puddle and its shine (gray)
POOL_S, POOL_R = 1.6, 1.05                     # the puddle grows over POOL_S seconds to a radius of POOL_R [m]
OUT = (1920, 1080)                        # the video [px]
HOLD = 3.0                                # the last frame is held this long at the end [s]


def simulated(run):
    """The shuttle model's drive of the run, as in its own simulation: (its track, moved from point I to the center G
    as the scene expects, and the time it hit someone or None)."""
    import shuttle_sim.simulation as sim
    from shuttle_sim.config import SimConfig
    r = sim.simulate(run, SimConfig()).result
    s = r.states
    yaw = np.array([q.yaw for q in s])
    track = SimpleNamespace(t=np.array([q.t for q in s]), x=np.array([q.x for q in s]) + G_AHEAD * np.cos(yaw),
                            y=np.array([q.y for q in s]) + G_AHEAD * np.sin(yaw), yaw=yaw,
                            speed=np.array([q.speed for q in s]))
    return track, r.collision_time


def times():
    """The time [s of the recording] of every frame of the video."""
    t, out = START, []
    lo, hi, slow = SLOW
    while t < END:
        out.append(t)
        w = np.clip(max(lo - t, t - hi) / .6, 0, 1)
        t += (slow + (1 - slow) * (3 * w * w - 2 * w ** 3)) / FPS
    return out


def render(folder, only=None):
    """Renders the frames (or only the times in `only`) as numbered PNG files into `folder`."""
    import pyvista as pv
    import scene  # noqa: F401  (puts the repository on the path)
    import scenes
    import vehicles
    import view
    from shuttle_sim.world.scenario import load_scenario, split_of
    if RUN is None:
        run, start, t = ga.picks()[KIND]
    else:
        run, start, t = RUN, START, (START + END) / 2
        ga.FOLLOW_MAX = 1e9                                  # the camera may go anywhere along the run
    sc = load_scenario(run, split_of(run))
    e, tr = sc.recorded_ego, sc.agents[0].track
    # the block and framing of the scenario's grid tile, so it matches the grid
    span = np.arange(start, start + ga.LOOP + ga.FADE, .1)
    pts = np.vstack([np.column_stack([np.interp(span, e.t, e.x), np.interp(span, e.t, e.y)]),
                     np.column_stack([np.interp(span, tr.t, tr.x), np.interp(span, tr.t, tr.y)])])
    lo, hi = pts.min(0), pts.max(0)
    mid, half = (lo + hi) / 2, min(max(hi - lo) / 2 + ga.MARGIN, ga.MAX_HALF)
    yaw = np.degrees(np.interp(t, e.t, np.unwrap(e.yaw)))
    scenes.SCENES["compare"] = dict(run=run, start=START, end=END, view="fixed",
                                    camera=float(45 + 90 * np.round((yaw + 140 - 45) / 90)) + TURN,
                                    block=(mid[0] - half, mid[0] + half, mid[1] - half, mid[1] + half))
    v = ga._follow_view()("compare", size=OUT)
    model, hit_at = simulated(run)
    v.tracks[0] = model                                      # the model's drive replaces the recorded one
    ramp = ga.FOLLOW_RAMP
    v.follow_from(model, tr, START - ramp, END - START + 2 * ramp, mid, half, CLOSER)
    # the real shuttle, see-through
    ghost = [v.pl.add_mesh(m, color=GHOST, opacity=.38, ambient=.5, diffuse=.6, render=False, reset_camera=False)
             for m, _ in vehicles.shuttle()]
    # after a hit, the child walks on as recorded, but as a ghost; the puddle grows where the model hit it. The child
    # is rebuilt every frame by road_users.py through vehicles.child, so that function is wrapped to mark its mesh,
    # and the view's add to draw a marked mesh see-through once the model has hit it
    hit_at = hit_at if hit_at is not None else np.inf
    hx, hy = float(np.interp(min(hit_at, tr.t[-1]), tr.t, tr.x)), float(np.interp(min(hit_at, tr.t[-1]), tr.t, tr.y))
    heading = math.degrees(float(np.interp(min(hit_at, model.t[-1]), model.t, np.unwrap(model.yaw))))
    plain, add = vehicles.child, v.add
    state = {"ghost": False}

    def child(*a, **k):
        m = plain(*a, **k)
        m.field_data["kid"] = [1]
        return m

    def added(mesh, color, specular=0.):
        if state["ghost"] and color is None and "kid" in mesh.field_data:
            return v.pl.add_mesh(mesh, color=GHOST, opacity=.38, ambient=.5, diffuse=.6, render=False,
                                 reset_camera=False)
        return add(mesh, color, specular)
    vehicles.child, v.add = child, added
    # the puddle's shape: circles (x, y, radius), merged
    blob = [(0, 0, 1.), (.55, .25, .55), (-.35, .45, .5), (.25, -.5, .45), (-.5, -.3, .4), (.9, -.1, .3)]
    from shapely.geometry import Point
    from shapely.ops import unary_union
    import scene as sc_
    shape = unary_union([Point(x, y).buffer(r, 32) for x, y, r in blob])
    pool = v.pl.add_mesh(sc_.flat(shape, .02), color=BLOOD, ambient=.6, diffuse=.5, specular=.6, specular_power=40,
                         render=False, reset_camera=False)
    shine = v.pl.add_mesh(sc_.flat(Point(-.25, .2).buffer(.22, 24).union(Point(.1, .35).buffer(.1, 16)), .03),
                          color=SHINE, lighting=False, render=False, reset_camera=False)
    h = math.radians(heading)
    pool_at = (hx, hy)                                           # exactly where the child was when hit
    font = ImageFont.load_default(size=34)
    for i, t in enumerate(only or times()):
        b = v.bounds(t)
        cx, cy = (b[0] + b[1]) / 2, (b[2] + b[3]) / 2
        # the ghost: the real shuttle where the recording has it (standing still after the recording ends)
        gt = min(t, e.t[-1])
        gx, gy = np.interp(gt, e.t, e.x), np.interp(gt, e.t, e.y)
        gyaw = np.degrees(np.interp(gt, e.t, np.unwrap(e.yaw)))
        m = pv.Transform().rotate_z(gyaw).translate((gx - cx, gy - cy, 0)).matrix
        for a in ghost:
            a.user_matrix = m
        state["ghost"] = t >= hit_at
        u = float(np.clip((t - hit_at) / POOL_S, 0, 1))
        for a in (pool, shine):
            a.visibility = bool(u > 0)
        if u > 0:
            r = POOL_R * (1 - (1 - u) ** 3)
            m = pv.Transform().scale(r, r, 1).rotate_z(heading + 20).translate((pool_at[0] - cx, pool_at[1] - cy, 0)).matrix
            pool.user_matrix = shine.user_matrix = m
        img = Image.fromarray(v.draw(float(t))).convert("RGB")
        legend(img, font)
        img.save(f"{folder}/{i:05d}.png", compress_level=6)


def legend(img, font):
    """Draws the legend at the bottom left: which shuttle is the model and which the real one."""
    d = ImageDraw.Draw(img)
    x, y = 70, OUT[1] - 120
    for k, (label, fill, alpha) in enumerate((("Simulation (model)", "#f4f5f7", 255), ("Real shuttle (recorded)", GHOST, 110))):
        yy = y + k * 50
        sw = Image.new("RGBA", (44, 26), (0, 0, 0, 0))
        ImageDraw.Draw(sw).rounded_rectangle([0, 0, 43, 25], 6, fill=fill + f"{alpha:02x}", outline="#555a63", width=2)
        img.paste(sw, (x, yy), sw)
        d.text((x + 60, yy + 13), label, fill="#333333", font=font, anchor="lm")


def main():
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    if len(sys.argv) > 1:                                    # stills: compare/out/still_<turn>_<n>.png
        import shutil
        with tempfile.TemporaryDirectory() as folder:
            render(folder, [float(x) for x in sys.argv[1:]])
            for i, x in enumerate(sys.argv[1:]):
                shutil.copy(f"{folder}/{i:05d}.png", os.path.join(HERE, "out", f"still_{TURN:g}_{x}.png"))
        return
    out = os.path.join(HERE, "out", "compare.mp4" if KIND == "pedestrian crossing" else f"compare_{KIND.replace(' ', '_')}.mp4")
    with tempfile.TemporaryDirectory() as folder:
        render(folder)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{folder}/%05d.png",
                        "-vf", f"tpad=stop_mode=clone:stop_duration={HOLD},scale=out_color_matrix=bt709:out_range=tv",
                        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                        "-color_range", "tv", "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt",
                        "yuv420p", "-movflags", "+faststart", out], check=True)
    print(out)


if __name__ == "__main__":
    main()
