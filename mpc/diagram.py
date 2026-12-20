"""The left half of the MPC animation, drawn with matplotlib: at the top, the current plan seen from above (the road,
the reference path dashed, the predicted states as dots from x_0 to x_N, and outlines of the shuttle at some of
them); below it, the plan over the horizon k = 0 ... N: the speed v_k against its reference, and the steering angle
delta_k against the feedforward angle and the steering limits. A ring around the shuttle marks each new plan."""
import functools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon as Patch
from scipy.spatial import cKDTree
from shapely.geometry import box

PANEL = (960, 1080)                   # the size of this half [px]
L, E, LENGTH, WIDTH = 2.80, .833, 4.05, 1.892     # the shuttle: wheelbase, point I to center G, length, width [m]
MAX_STEER = 29.2                      # the steering limit [deg]
INK, GHOST, BODY = "#1d1f24", "#a9adb5", "#f1f2f4"
PLAN, APPLIED, REF = "#e07a1f", "#d9472b", "#8d929b"   # the plan, the step applied now, the references
ROAD = "#eceef1"
MAP = (.0, .35, 1., 1.)               # the part of the panel the map takes (x0, y0, x1, y1, as shares of it)
GHOSTS = (12, 25, 50)                 # the steps k of the plan where an outline of the shuttle is drawn
FOLLOW = .8                           # the view follows the shuttle and its plan smoothed over this many seconds
PULSE = .2                            # a new plan shows as a widening ring around the shuttle for this long [s]

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 30})


@functools.lru_cache(maxsize=None)
def roads(x0, y0, x1, y1):
    """The road surface within the box, as (outlines, holes), read from the map once."""
    import scene
    shape = scene.road_surface_curbed(scene.load_map()).intersection(box(x0, y0, x1, y1))
    return [np.asarray(p.exterior.coords) for p in scene.polygons(shape)], \
        [np.asarray(h.coords) for p in scene.polygons(shape) for h in p.interiors]


class Plans:
    """The recorded plans (record.py), and the shuttle's pose at any time between them."""

    def __init__(self, d):
        self.t, self.state, self.plan, self.inputs, self.vref = d["t"], d["state"], d["plan"], d["inputs"], d["vref"]
        self.path = d["path"]
        self.tree = cKDTree(self.path[:, :2])
        lo, hi = self.path[:, :2].min(0) - 40, self.path[:, :2].max(0) + 40
        self.area = (*lo, *hi)

    def index(self, t):
        """The plan in force at time t: the last one made before it."""
        return max(int(np.searchsorted(self.t, t, side="right")) - 1, 0)

    def pose(self, t):
        """The shuttle at time t: (x, y) of its point I, heading and speed, interpolated between plans."""
        i = self.index(t)
        j = min(i + 1, len(self.t) - 1)
        f = 0. if j == i else (t - self.t[i]) / (self.t[j] - self.t[i])
        a, b = self.state[i], self.state[j]
        x, y, yaw, v = (a[k] + f * (b[k] - a[k]) for k in range(4))
        return np.array([x, y]), yaw, v

    def feedforward(self, i):
        """The feedforward steering angle [deg] for every step of plan i: the angle that follows the path's curvature
        kappa exactly, delta_ff = arctan(L kappa), at the path point nearest each predicted position."""
        k = self.tree.query(self.plan[i][:-1, :2])[1]
        return np.degrees(np.arctan(L * self.path[k, 4]))


def outline(I, yaw):
    """The shuttle's outline seen from above, with its point I at I and heading yaw."""
    u, n = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
    G = I + E * u
    shape = box(-LENGTH / 2, -WIDTH / 2, LENGTH / 2, WIDTH / 2).buffer(-.32).buffer(.32, quad_segs=6)
    return np.array([G + x * u + y * n for x, y in shape.exterior.coords])


def view(plans, t):
    """The map's view at time t, as (center, half height) [m]: framing the shuttle and its plan, smoothed over
    FOLLOW seconds."""
    boxes = []
    for x in np.linspace(max(t - FOLLOW, plans.t[0]), t, 10):
        pts = np.vstack([plans.plan[plans.index(x)][:, :2], plans.pose(x)[0]])
        boxes.append(np.r_[pts.min(0), pts.max(0)])
    lo, hi = np.mean(boxes, 0)[:2] - 4.5, np.mean(boxes, 0)[2:] + 4.5
    x0, y0, x1, y1 = MAP
    w, h = PANEL[0] * (x1 - x0), PANEL[1] * (y1 - y0)
    half = max((hi[1] - lo[1]) / 2, (hi[0] - lo[0]) / 2 * h / w)
    return (lo + hi) / 2, half


def picture(plans, t):
    """The left half at time t as an RGB array."""
    fig = plt.figure(figsize=(PANEL[0] / 100, PANEL[1] / 100), dpi=100)
    x0, y0, x1, y1 = MAP
    ax = fig.add_axes([x0, y0, x1 - x0, y1 - y0])
    ax.set_axis_off()
    (cx, cy), half = view(plans, t)
    hw = half * PANEL[0] * (x1 - x0) / (PANEL[1] * (y1 - y0))
    ax.set_xlim(cx - hw, cx + hw)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal")
    outer, holes = roads(*plans.area)
    for ring in outer:
        ax.add_patch(Patch(ring, closed=True, facecolor=ROAD, edgecolor="none", zorder=0))
    for ring in holes:
        ax.add_patch(Patch(ring, closed=True, facecolor="white", edgecolor="none", zorder=0))

    i = plans.index(t)
    plan, inputs = plans.plan[i], plans.inputs[i]
    I, yaw, v = plans.pose(t)
    ax.plot(plans.path[:, 0], plans.path[:, 1], color=REF, lw=2, linestyle=(0, (7, 5)), zorder=1)
    for k in GHOSTS:
        ax.add_patch(Patch(outline(plan[k, :2], plan[k, 3]), closed=True, facecolor="none", edgecolor=PLAN,
                           lw=1.4, alpha=.25 + .35 * (1 - k / 50), zorder=2))
    ax.plot(plan[:, 0], plan[:, 1], color=PLAN, lw=2, alpha=.5, zorder=3)
    ax.scatter(plan[1:, 0], plan[1:, 1], s=26, color=PLAN, zorder=4, linewidths=0)
    ax.add_patch(Patch(outline(I, yaw), closed=True, facecolor=BODY, edgecolor=INK, lw=2, zorder=5))
    ax.plot(*I, "o", ms=11, color=APPLIED, zorder=6)
    age = t - plans.t[i]
    if age < PULSE:
        ax.add_patch(Circle(I, .6 + 2.2 * age / PULSE, fill=False, color=PLAN, lw=2.5, alpha=1 - age / PULSE,
                            zorder=6))
    u = (plan[-1, :2] - plan[-2, :2]) / max(np.linalg.norm(plan[-1, :2] - plan[-2, :2]), 1e-6)
    n = np.array([-u[1], u[0]])
    ax.text(*(plan[-1, :2] + 1.3 * u), "$x_N$", color=PLAN, ha="center", va="center", fontsize=32, zorder=7)
    ax.text(*(I - 3.3 * np.array([np.cos(yaw), np.sin(yaw)]) - .6 * n), "$x_0$", color=INK, ha="center",
            va="center", fontsize=32, zorder=7)

    # the two plots of the horizon, k = 0 ... N: speed against its reference, steering against the feedforward
    # angle; the big dot is the step applied now
    k = np.arange(len(plan))
    for row, (top, ylabel) in enumerate(((.295, "$v$"), (.155, r"$\delta$"))):
        p = fig.add_axes([.12, top - .1, .8, .105])
        for side in ("top", "right"):
            p.spines[side].set_visible(False)
        p.spines["left"].set_color(GHOST)
        p.spines["bottom"].set_color(GHOST)
        p.set_xlim(-1, 51)
        p.set_xticks([0, 50])
        p.set_xticklabels(["$0$", "$N$"] if row else ["", ""], fontsize=24)
        p.set_yticks([])
        p.tick_params(colors=GHOST, length=4)
        p.set_ylabel(ylabel, rotation=0, fontsize=32, labelpad=26, va="center", color=INK)
        if row == 0:
            p.step(k[1:], plans.vref[i], where="pre", color=REF, lw=2, linestyle=(0, (5, 4)))
            p.plot(k, plan[:, 2], color=PLAN, lw=2.2, marker="o", ms=3.5)
            p.plot(0, plan[0, 2], "o", ms=10, color=APPLIED)
            p.set_ylim(0, 4.6)
            p.text(51.5, 3.9, r"$v^{\mathrm{ref}}_k$", color=REF, fontsize=24, va="center")     # labels at fixed
                                                                                                # places
            p.text(51.5, 1.4, "$v_k$", color=PLAN, fontsize=24, va="center")
        else:
            p.axhline(MAX_STEER, color=GHOST, lw=1.2, linestyle=(0, (2, 3)))
            p.axhline(-MAX_STEER, color=GHOST, lw=1.2, linestyle=(0, (2, 3)))
            ff = plans.feedforward(i)
            p.step(k[:-1], ff, where="post", color=REF, lw=2, linestyle=(0, (5, 4)))
            d = np.degrees(inputs[:, 1])
            p.plot(k[:-1], d, color=PLAN, lw=2.2, marker="o", ms=3.5)
            p.plot(0, d[0], "o", ms=10, color=APPLIED)
            p.set_ylim(-MAX_STEER - 4, MAX_STEER + 4)
            p.text(51.5, MAX_STEER + 2, r"$\delta_{\max}$", color=GHOST, fontsize=22, va="center")
            p.text(51.5, 6, r"$\delta_k$", color=PLAN, fontsize=24, va="center")
            p.text(51.5, -20, r"$\delta^{\mathrm{ff}}_k$", color=REF, fontsize=24, va="center")
            p.set_xlabel("$k$", fontsize=26, labelpad=-14, color=INK)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img
