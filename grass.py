"""Grass blades on the grass areas of the map, for a living look up close.

The blades are scattered at random, in tufts, with smoothly varying patches of thicker and thinner, drier and fresher
grass. Each blade is a single triangle. They are placed once for the whole area, and each frame only those inside the
visible block are drawn; blades near the block's edge are shorter, so the grass grows in at the edge."""
import numpy as np
import pyvista as pv
import shapely

import colors
import scene

TUFTS = 20                    # tufts per square meter where the grass is thickest
BLADES = 6                    # blades per tuft
HEIGHT = (.20, .58)           # blade height in the thinnest and the thickest patches [m]
WIDTH = .060                  # blade width at its foot [m]


def rgb(h):
    """A hex color as an array of three numbers 0-255."""
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def patches(rng, p, size):
    """A smooth random field with values 0 to 1 at the points p (n x 2), varying over patches of about `size`
    meters: the sum of seven sine waves in random directions."""
    v = np.zeros(len(p))
    for _ in range(7):
        a, k = rng.uniform(0, 2 * np.pi), 2 * np.pi / (size * rng.uniform(.7, 1.8))
        v += np.sin(k * (p[:, 0] * np.cos(a) + p[:, 1] * np.sin(a)) + rng.uniform(0, 2 * np.pi))
    return np.clip(.5 + v / 6, 0, 1)


class Grass:
    def __init__(self, area, shadows, seed=3):
        """Scatters the blades over `area` (a shapely shape, map coordinates). shadows: shapes of the shadows of
        props standing on the grass; blades inside one are drawn darker while that prop is shown."""
        rng = np.random.default_rng(seed)
        area = area.buffer(-.12)                     # keep blades off the curbs
        x0, y0, x1, y1 = area.bounds
        p = rng.uniform((x0, y0), (x1, y1), (int((x1 - x0) * (y1 - y0) * TUFTS), 2))
        p = p[shapely.contains_xy(area, p[:, 0], p[:, 1])]
        thick = patches(rng, p, 5.)                  # thick and thin patches
        keep = rng.uniform(size=len(p)) < .25 + .75 * thick
        # each tuft becomes BLADES blades around it, each turned, tall and leaning at random
        p, thick = p[keep], thick[keep]
        tone = patches(rng, p, 8.)                   # drier and fresher patches, for the color of the tips
        p, thick, tone = (np.repeat(a, BLADES, axis=0) for a in (p, thick, tone))
        n = len(p)
        self.foot = p + rng.normal(0, .07, (n, 2))
        ok = shapely.contains_xy(area, self.foot[:, 0], self.foot[:, 1])
        turn = rng.uniform(0, 2 * np.pi, n)
        h = (HEIGHT[0] + (HEIGHT[1] - HEIGHT[0]) * thick) * rng.uniform(.6, 1.15, n)
        lean, away = h * rng.uniform(.05, .45, n), rng.uniform(0, 2 * np.pi, n)
        side = np.column_stack([np.cos(turn), np.sin(turn), np.zeros(n)]) * WIDTH / 2
        tip = np.column_stack([lean * np.cos(away), lean * np.sin(away), h])
        self.shape = np.stack([-side, side, tip], axis=1)     # the triangle's corners, relative to its foot
        # the tip's color between dry and fresh, the foot darker, shaded along the blade
        mix = np.clip(tone + rng.normal(0, .15, n), 0, 1)[:, None]
        top = rgb(colors.GRASS_TIPS[0]) * (1 - mix) + rgb(colors.GRASS_TIPS[1]) * mix
        low = np.tile(rgb(colors.GRASS) * .80, (n, 1))
        c = np.stack([low, low, top], axis=1)
        self.color = c
        self.foot, self.shape, self.color = self.foot[ok], self.shape[ok], self.color[ok]
        self.under = np.full(len(self.foot), len(shadows))      # which shadow each blade stands in; len(shadows): none
        for i, s in enumerate(shadows):
            if not s.is_empty:
                self.under[shapely.contains_xy(s, self.foot[:, 0], self.foot[:, 1])] = i

    def mesh(self, b, center, grow, shown):
        """The blades inside the block b = (x0, x1, y0, y1) as one mesh, moved so that `center` is at the origin
        (as the rest of the frame). grow: blades within this distance of the block's edge are shorter, 0 for none.
        shown: per shadow, how far its prop has appeared (0 to 1), which sets how dark its shadow is. None when no
        blade is inside."""
        x, y = self.foot.T
        edge = np.minimum(np.minimum(x - b[0], b[1] - x), np.minimum(y - b[2], b[3] - y)) - .05
        k = edge > 0
        if not k.any():
            return None
        size = np.clip(edge[k] / grow, .0, 1.)[:, None, None] if grow else 1.
        pts = self.shape[k] * size
        pts[:, :, 0] += (x[k] - center[0])[:, None]
        pts[:, :, 1] += (y[k] - center[1])[:, None]
        pts[:, :, 2] += scene.GRASS_H
        n = int(k.sum())
        m = pv.PolyData(pts.reshape(-1, 3), np.column_stack([np.full(n, 3), np.arange(3 * n).reshape(-1, 3)]).ravel())
        dim = np.clip(np.r_[shown, 0.], 0, 1)[self.under[k]][:, None, None]   # 0 in the sun, 1 in a full shadow
        m["rgb"] = (self.color[k] * (1 - dim * (.40, .38, .20))).reshape(-1, 3).astype(np.uint8)
        return m
