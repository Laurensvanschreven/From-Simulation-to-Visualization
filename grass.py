"""Blades of grass on the grass areas: random, not in the map."""
import numpy as np
import pyvista as pv
import shapely

import colors
import scene

TUFTS = 20                    # tufts per m2 where the grass is thickest
BLADES = 6                    # per tuft
HEIGHT = (.20, .58)           # of a blade, lowest and highest patches [m]
WIDTH = .060                  # at the foot [m]


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def patches(rng, p, size):
    """A smooth random value 0..1 at the points p, with patches of about `size` meters."""
    v = np.zeros(len(p))
    for _ in range(7):
        a, k = rng.uniform(0, 2 * np.pi), 2 * np.pi / (size * rng.uniform(.7, 1.8))
        v += np.sin(k * (p[:, 0] * np.cos(a) + p[:, 1] * np.sin(a)) + rng.uniform(0, 2 * np.pi))
    return np.clip(.5 + v / 6, 0, 1)


class Grass:
    def __init__(self, area, shadows, seed=3):
        """Blades over `area`; those standing in one of the `shadows` are darker."""
        rng = np.random.default_rng(seed)
        area = area.buffer(-.12)
        x0, y0, x1, y1 = area.bounds
        p = rng.uniform((x0, y0), (x1, y1), (int((x1 - x0) * (y1 - y0) * TUFTS), 2))
        p = p[shapely.contains_xy(area, p[:, 0], p[:, 1])]
        thick = patches(rng, p, 5.)
        keep = rng.uniform(size=len(p)) < .25 + .75 * thick
        p, thick = p[keep], thick[keep]
        tone = patches(rng, p, 8.)
        p, thick, tone = (np.repeat(a, BLADES, axis=0) for a in (p, thick, tone))
        n = len(p)
        self.foot = p + rng.normal(0, .07, (n, 2))
        ok = shapely.contains_xy(area, self.foot[:, 0], self.foot[:, 1])
        turn = rng.uniform(0, 2 * np.pi, n)
        h = (HEIGHT[0] + (HEIGHT[1] - HEIGHT[0]) * thick) * rng.uniform(.6, 1.15, n)
        lean, away = h * rng.uniform(.05, .45, n), rng.uniform(0, 2 * np.pi, n)
        side = np.column_stack([np.cos(turn), np.sin(turn), np.zeros(n)]) * WIDTH / 2
        tip = np.column_stack([lean * np.cos(away), lean * np.sin(away), h])
        self.shape = np.stack([-side, side, tip], axis=1)
        mix = np.clip(tone + rng.normal(0, .15, n), 0, 1)[:, None]
        top = rgb(colors.GRASS_TIPS[0]) * (1 - mix) + rgb(colors.GRASS_TIPS[1]) * mix
        low = np.tile(rgb(colors.GRASS) * .80, (n, 1))
        c = np.stack([low, low, top], axis=1)
        self.color = c
        self.foot, self.shape, self.color = self.foot[ok], self.shape[ok], self.color[ok]
        self.under = np.full(len(self.foot), len(shadows))      # whose shadow a blade stands in; the last: none
        for i, s in enumerate(shadows):
            if not s.is_empty:
                self.under[shapely.contains_xy(s, self.foot[:, 0], self.foot[:, 1])] = i

    def mesh(self, b, center, grow, shown):
        """The blades inside the block b = (x0, x1, y0, y1), rising over `grow` meters from its edge.
        shown: per shadow, how far its object has appeared (0 to 1)."""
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
        dim = np.clip(np.r_[shown, 0.], 0, 1)[self.under[k]][:, None, None]
        m["rgb"] = (self.color[k] * (1 - dim * (.40, .38, .20))).reshape(-1, 3).astype(np.uint8)
        return m
