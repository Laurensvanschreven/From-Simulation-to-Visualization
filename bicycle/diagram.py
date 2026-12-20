"""Left half: the kinematic bicycle model as in the paper (Fig. 2, bottom), following the drive. Symbols only."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Polygon as Patch
from shapely.geometry import box

from bike import (BODY, E, GHOST, GLASS, INK, L, LENGTH, PATH, STEER, TURN, WHEEL, WIDTH, geometry, heading,
                    left_of, real_wheels, wheel_angle)

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 34})

PANEL = (960, 1080)
HALF = 7.8                        # half the panel's height [m]
GRID, GRID_COLOR = 2.0, "#e6e8ec"
FOLLOW = .6                       # the view follows the shuttle this many seconds behind: smooth


def rect(center, angle, size, **kw):
    a, b = size[0] / 2, size[1] / 2
    u, n = heading(angle), left_of(angle)
    return Patch([center + x * u + y * n for x, y in ((-a, -b), (a, -b), (a, b), (-a, b))], closed=True, **kw)


def outline(G, psi):
    shape = box(-LENGTH / 2, -WIDTH / 2, LENGTH / 2, WIDTH / 2).buffer(-.32).buffer(.32, quad_segs=8)
    glass = [box(LENGTH / 2 - .62, -WIDTH / 2 + .2, LENGTH / 2 - .22, WIDTH / 2 - .2),
             box(-LENGTH / 2 + .22, -WIDTH / 2 + .2, -LENGTH / 2 + .55, WIDTH / 2 - .2)]
    u, n = heading(psi), left_of(psi)
    out = lambda g: np.array([G + x * u + y * n for x, y in g.exterior.coords])  # noqa: E731
    return out(shape), [out(g.buffer(.08, quad_segs=4)) for g in glass]


def follow(motion, t):
    """Where the view looks: the center G, smoothed over the last FOLLOW seconds."""
    ts = np.linspace(max(t - FOLLOW, 0), t, 12)
    return np.mean([motion.at(x)[0] + E * heading(motion.at(x)[1]) for x in ts], axis=0)


def measure(ax, p0, p1, side, label, gap=.5):
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    n = np.array([-d[1], d[0]]) * np.sign(side)
    a, b = p0 + abs(side) * n, p1 + abs(side) * n
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="<|-|>", mutation_scale=16, lw=1.4, color=INK, shrinkA=0,
                                 shrinkB=0, zorder=6))
    for p, q in ((p0, a), (p1, b)):
        ax.plot(*np.column_stack([p + .12 * n, q + .1 * n]), color=INK, lw=.9, zorder=6)
    ax.text(*((a + b) / 2 + gap * n), label, ha="center", va="center", color=INK, fontsize=30, zorder=6)


def picture(motion, t):
    fig = plt.figure(figsize=(PANEL[0] / 100, PANEL[1] / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    cx, cy = follow(motion, t)
    hw = HALF * PANEL[0] / PANEL[1]
    ax.set_xlim(cx - hw, cx + hw)
    ax.set_ylim(cy - HALF, cy + HALF)
    ax.set_aspect("equal")
    for x in np.arange(np.floor((cx - hw) / GRID), np.ceil((cx + hw) / GRID) + 1) * GRID:
        ax.axvline(x, color=GRID_COLOR, lw=1.2, zorder=0)
    for y in np.arange(np.floor((cy - HALF) / GRID), np.ceil((cy + HALF) / GRID) + 1) * GRID:
        ax.axhline(y, color=GRID_COLOR, lw=1.2, zorder=0)

    k = motion.index(t)
    I, psi, delta, v, _ = motion.at(t)
    G, F, icr = geometry(I, psi, delta)
    u, n = heading(psi), left_of(psi)
    turning = min(1., abs(np.degrees(delta)) / 2.)             # the turning center shows from 2 deg on
    moving = min(1., v / .4)

    # where I has been
    ax.plot(motion.p[:k + 1:6, 0], motion.p[:k + 1:6, 1], color=PATH, lw=3.4, solid_capstyle="round", zorder=1)

    # the turning center, its radius, the circle I drives on, and every wheel's line to it
    if icr is not None and turning > 0:
        R = L / np.tan(delta)
        ax.add_patch(Circle(icr, abs(R), fill=False, color=TURN, lw=1.4, linestyle=(0, (6, 5)), alpha=.45 * turning,
                            zorder=1))
        for p in real_wheels(I, psi):
            ax.plot(*np.column_stack([p, icr]), color=GHOST, lw=1.1, alpha=.8 * turning, zorder=1)
        for p in (I, F):
            ax.plot(*np.column_stack([p, icr]), color=TURN, lw=2.4, alpha=turning, zorder=4)
        ax.plot(*icr, "o", ms=15, color=TURN, alpha=turning, zorder=8)
        out = (icr - I) / np.linalg.norm(icr - I)
        ax.text(*(icr + .85 * out), "ICR", color=TURN, ha="center", va="center", fontsize=28,
                alpha=turning, zorder=8)
        ax.text(*((I + icr) / 2 - .75 * u), r"$R = 1/\kappa$", color=TURN, ha="center", va="center", fontsize=30,
                alpha=turning, zorder=8)

    # the body, the real wheels turned the way they roll, the single track
    body, glass = outline(G, psi)
    ax.add_patch(Patch(body, closed=True, facecolor=BODY, edgecolor=GHOST, lw=2.2, zorder=2))
    for g in glass:
        ax.add_patch(Patch(g, closed=True, facecolor=GLASS, edgecolor="none", zorder=2))
    for p in real_wheels(I, psi):
        ax.add_patch(rect(p, wheel_angle(I, psi, delta, p), WHEEL, facecolor=GHOST, edgecolor="none", zorder=3))
    ax.plot(*np.column_stack([I - .9 * u, F + .9 * u]), color=INK, lw=1.3, linestyle=(0, (10, 3, 2, 3)), zorder=4)
    ax.add_patch(rect(I, psi, (.8, .26), facecolor="white", edgecolor=INK, lw=2, zorder=5))
    ax.add_patch(rect(F, psi + delta, (.8, .26), facecolor="white", edgecolor=STEER, lw=2.6, zorder=5))
    ax.plot(*I, "o", ms=11, mfc="white", mec=INK, mew=2.2, zorder=7)
    ax.plot(*G, "o", ms=10, color=INK, zorder=7)
    ax.text(*(G - .36 * n - .3 * u), "$G$", ha="center", va="center", fontsize=30, zorder=7)
    ax.text(*(I + .5 * n - .38 * u), "$I$", ha="center", va="center", fontsize=30, zorder=7)
    measure(ax, I, F, -(WIDTH / 2 + 1.25), "$L$")
    measure(ax, I, G, WIDTH / 2 + .35, "$e$", gap=.38)

    # delta at the front wheel
    ax.plot(*np.column_stack([F, F + 1.3 * u]), color=STEER, lw=1.2, zorder=6)
    lo, hi = sorted((np.degrees(psi), np.degrees(psi + delta)))
    if hi - lo > .3:
        ax.add_patch(Arc(F, 2.0, 2.0, theta1=lo, theta2=hi, color=STEER, lw=2.6, zorder=6))
    side = np.sign(delta) if abs(delta) > 1e-3 else 1
    ax.text(*(F + 1.5 * u + .45 * side * n), r"$\delta$", color=STEER, ha="center", va="center", fontsize=34,
            zorder=8)

    # the speed at I, and the yaw rate around G
    if moving > 0:
        tip = I + (.5 + .45 * v) * u
        ax.add_patch(FancyArrowPatch(I, tip, arrowstyle="-|>", mutation_scale=24, lw=3, color=INK, shrinkA=0,
                                     shrinkB=0, alpha=moving, zorder=9))
        ax.text(*(tip + .42 * n - .15 * u), "$v$", ha="center", va="center", fontsize=32, alpha=moving, zorder=9)
    yaw = v / L * np.tan(delta)
    if abs(yaw) > .02:
        a = min(1., abs(yaw) / .08)
        r, start = .5, np.degrees(psi) - 90 - 55 * np.sign(yaw)          # on the right of the body, around G
        sweep = 110 * np.sign(yaw)
        hub = G - .62 * n
        pts = [hub + r * heading(np.radians(start + sweep * f)) for f in np.linspace(0, 1, 24)]
        ax.add_patch(FancyArrowPatch(pts[-3], pts[-1], arrowstyle="-|>", mutation_scale=16, lw=2, color=INK,
                                     shrinkA=0, shrinkB=0, alpha=a, zorder=9))
        ax.plot(*np.array(pts[:-1]).T, color=INK, lw=2, alpha=a, zorder=9)
        ax.text(*(G - 1.55 * n), r"$\dot\psi$", ha="center", va="center",
                fontsize=30, alpha=a, zorder=9)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img
