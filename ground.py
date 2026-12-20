"""Texture on the ground, all drawn by hand, not in the map: tiles on the walkways, specks in the asphalt."""
import numpy as np
import pyvista as pv
import shapely
from shapely.geometry import LineString, box
from shapely.ops import linemerge, substring, unary_union

ROW, LENGTH, JOINT = .50, (.45, 1.25), .030      # depth of a row, shortest and longest tile, width of the cement [m]
GROOVE = .012                                     # the cement lies this much lower than the tiles [m]
CURB_W, CURB_ROUND = .24, .085                   # curb stones: width, radius of the round edges [m]
STONE, SEAM = 1.2, .025                          # length of a curb stone, gap to the next [m]
SPECKS, SPECK = 22, (.018, .050)                 # per m2; smallest and largest radius [m]


def lines_of(g):
    if g.geom_type == "LineString":
        return [g] if g.length > .3 else []
    return [q for p in getattr(g, "geoms", []) for q in lines_of(p)]


def even(line, step=.15, window=5):
    """A line with evenly spaced points, its small kinks (joints between map pieces) smoothed out."""
    n = max(int(round(line.length / step)), 2)
    p = np.array([line.interpolate(s).coords[0] for s in np.linspace(0, line.length, n + 1)])
    ring = np.hypot(*(p[0] - p[-1])) < .01
    for _ in range(2):
        q = np.vstack([p[-window - 1:-1], p, p[1:window + 1]]) if ring else \
            np.vstack([2 * p[0] - p[window:0:-1], p, 2 * p[-1] - p[-2:-window - 2:-1]]) if n > window else None
        if q is None:
            break
        k = np.ones(2 * (window // 2) + 1) / (2 * (window // 2) + 1)
        m = window - window // 2
        p = np.column_stack([np.convolve(q[:, i], k, "valid")[m:m + len(p)] for i in (0, 1)])
    return p


def normals(p):
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
    return np.column_stack([-t[:, 1], t[:, 0]])


def inward(p, area):
    """Normals of line p on the side where `area` is."""
    n = normals(p)
    side = [shapely.contains_xy(area, *(p + s * .12 * n).T).mean() for s in (1, -1)]
    return n if side[0] >= side[1] else -n


class Curb:
    """Rounded curb stones along the edges of a paved area, like a tube."""
    def __init__(self, edges, paved, top):
        """edges: lines along the paved area's border; the stones lie just inside it."""
        self.stones, shapes = [], []
        for line in lines_of(linemerge(edges) if edges.geom_type != "LineString" else edges):
            p = even(line)
            mid = LineString(p + inward(p, paved) * (CURB_W / 2 - .02))
            shapes.append(mid.buffer(CURB_W / 2, cap_style="flat"))
            n = max(int(round(mid.length / STONE)), 1)
            for a, b in zip(np.linspace(0, mid.length, n + 1)[:-1], np.linspace(0, mid.length, n + 1)[1:]):
                self.stones.append(substring(mid, a + SEAM / 2, b - SEAM / 2))
        self.shape = unary_union(shapes)
        self.box = np.array([s.bounds for s in self.stones])
        # the profile, from one foot over the round top to the other
        r, w = CURB_ROUND, CURB_W / 2
        a = np.linspace(np.pi, np.pi / 2, 5)
        left = np.column_stack([-w + r + r * np.cos(a), top - r + r * np.sin(a)])
        self.profile = np.vstack([[-w, -.05], left, left[::-1] * (-1, 1), [w, -.05]])

    def mesh(self, x0, x1, y0, y1):
        area, points, faces, n, k = box(x0, y0, x1, y1), [], [], 0, len(self.profile)
        b = self.box
        for i in np.flatnonzero((b[:, 2] > x0) & (b[:, 0] < x1) & (b[:, 3] > y0) & (b[:, 1] < y1)):
            whole = b[i, 0] > x0 + .2 and b[i, 2] < x1 - .2 and b[i, 1] > y0 + .2 and b[i, 3] < y1 - .2
            for s in [self.stones[i]] if whole else lines_of_any(self.stones[i].intersection(area)):
                p = np.asarray(s.coords)[:, :2]
                p = p[np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-4]]
                if len(p) < 2:
                    continue
                q = p[:, None] + normals(p)[:, None] * self.profile[None, :, :1]
                if not whole:
                    q = np.clip(q, (x0, y0), (x1, y1))
                z = np.broadcast_to(self.profile[:, 1], (len(p), k))
                points.append(np.dstack([q, z]).reshape(-1, 3))
                g = n + np.arange(len(p) * k).reshape(len(p), k)
                f = np.stack([g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]], -1).reshape(-1, 4)
                faces += [np.column_stack([np.full(len(f), 4), f]).ravel(), [k, *g[0]], [k, *g[-1][::-1]]]
                n += len(p) * k
        return pv.PolyData(np.vstack(points), np.hstack(faces)) if points else None


def lines_of_any(g):
    return [g] if g.geom_type == "LineString" and g.length > .01 else [q for p in getattr(g, "geoms", []) for q in lines_of_any(p)]


class Tiles:
    """Raised tiles in rows along the road's curb, of random length, with lower cement between them."""
    def __init__(self, edges, inner, solid, low, top):
        """edges: the road side of the walkway, inner: what to pave, solid: function (shape, z0, z1) -> mesh."""
        self.solid, self.low, self.top = solid, low, top
        rng, shapes = np.random.default_rng(5), []
        lines = [even(s) for s in lines_of(linemerge(edges) if edges.geom_type != "LineString" else edges)]
        near = unary_union([LineString(p) for p in lines])
        for p in lines:
            nrm, s = inward(p, inner.buffer(CURB_W + .1)), np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]

            def at(a, d):
                return np.column_stack([np.interp(a, s, p[:, i] + d * nrm[:, i]) for i in (0, 1)])
            cuts = None
            for row in range(int(8 / ROW)):
                d0 = CURB_W + row * ROW
                cuts = random_cuts(rng, s[-1], cuts)
                a0, a1 = np.clip(cuts[:-1] + JOINT / 2, 0, s[-1]), np.clip(cuts[1:] - JOINT / 2, 0, s[-1])
                u, v = d0 + JOINT / 2, d0 + ROW - JOINT / 2
                q = shapely.polygons(np.stack([at(a0, u), at(a1, u), at(a1, v), at(a0, v)], 1))
                c = shapely.centroid(q)
                ok = shapely.is_valid(q) & (shapely.area(q) > .01) & shapely.intersects(q, inner)
                ok &= np.abs(shapely.distance(c, near) - (u + v) / 2) < .08
                shapes.append(q[ok])
        # wide or far corners the rows do not reach: straight rows
        rest = inner.difference(unary_union(np.concatenate(shapes)).buffer(JOINT)).buffer(-.12).buffer(.12)
        x0, y0, x1, y1 = rest.bounds if not rest.is_empty else (0, 0, 0, 0)
        cuts, rows = None, []
        for y in np.arange(y0, y1, ROW):
            cuts = random_cuts(rng, x1 - x0, cuts)
            rows.append(shapely.box(x0 + cuts[:-1] + JOINT / 2, y + JOINT / 2, x0 + cuts[1:] - JOINT / 2, y + ROW - JOINT / 2))
        if rows:
            rows = np.concatenate(rows)
            rows = shapely.intersection(rows[shapely.intersects(rows, rest)], rest)
            shapes.append(rows[~shapely.is_empty(rows)])
        q = shapely.intersection(np.concatenate(shapes), inner.buffer(-JOINT / 2))
        q = q[shapely.area(q) > .004]
        self.q, self.box = q, shapely.bounds(q)
        self.tone = rng.choice(3, len(q), p=(.55, .27, .18))
        self.made = [solid(g, low, top) for g in q]

    def mesh(self, x0, x1, y0, y1):
        """One mesh per tone."""
        b, area = self.box, box(x0, y0, x1, y1)
        seen = (b[:, 2] > x0) & (b[:, 0] < x1) & (b[:, 3] > y0) & (b[:, 1] < y1)
        whole = (b[:, 0] >= x0) & (b[:, 2] <= x1) & (b[:, 1] >= y0) & (b[:, 3] <= y1)
        out = []
        for tone in range(3):
            k = np.flatnonzero(seen & (self.tone == tone))
            parts = [self.made[i] if whole[i] else self.solid(self.q[i].intersection(area), self.low, self.top) for i in k]
            parts = [m for m in parts if m is not None]
            out.append(joined(parts))
        return out


def random_cuts(rng, length, before):
    """Where the tiles of a row end; joints stay away from those of the row before."""
    out = [-rng.uniform(0, LENGTH[0])]
    while out[-1] < length:
        options = out[-1] + rng.uniform(*LENGTH, 12)
        gap = np.full(12, 1.) if before is None else np.abs(options[:, None] - before).min(1)
        good = np.flatnonzero(gap > .14)
        out.append(options[good[0] if len(good) else gap.argmax()])
    return np.array(out)


def joined(parts):
    """Many small meshes as one (much faster than pv.merge)."""
    if not parts:
        return None
    faces, n = [], 0
    for m in parts:
        f, i = m.faces.copy(), 0
        while i < len(f):
            k = f[i]
            f[i + 1:i + 1 + k] += n
            i += k + 1
        faces.append(f)
        n += m.n_points
    return pv.PolyData(np.vstack([m.points for m in parts]), np.hstack(faces))


class Specks:
    """Small irregular four-cornered grains, fixed to the map."""
    def __init__(self, road, seed):
        rng = np.random.default_rng(seed)
        x0, y0, x1, y1 = road.bounds
        p = rng.uniform((x0, y0), (x1, y1), (int((x1 - x0) * (y1 - y0) * SPECKS / 2), 2))
        self.p = p = p[shapely.contains_xy(road.buffer(-SPECK[1]), p[:, 0], p[:, 1])]
        n = len(p)
        a = rng.uniform(0, 2 * np.pi, n)[:, None] + np.arange(4) * np.pi / 2
        r = rng.uniform(*SPECK, n)[:, None] * rng.uniform(.6, 1.2, (n, 4))
        self.shape = np.stack([r * np.cos(a), r * np.sin(a)], 2)

    def mesh(self, x0, x1, y0, y1, z):
        x, y = self.p.T
        m = SPECK[1] * 1.3
        k = (x > x0 + m) & (x < x1 - m) & (y > y0 + m) & (y < y1 - m)
        q = (self.p[k][:, None] + self.shape[k]).reshape(-1, 2)
        n = int(k.sum())
        if n == 0:
            return None
        return pv.PolyData(np.column_stack([q, np.full(len(q), z)]),
                           np.column_stack([np.full(n, 4), np.arange(4 * n).reshape(-1, 4)]).ravel())
