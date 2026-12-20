"""Detail on the ground that the map does not have: rounded curb stones, tiled walkways and grains in the asphalt.

Each is built once for the whole map area of a scene, in map coordinates, and mesh(x0, x1, y0, y1) returns only
the part inside the visible block, cut off at the block's edges. Random choices use fixed seeds, so the same place
looks the same in every frame and every render."""
import numpy as np
import pyvista as pv
import shapely
from shapely.geometry import LineString, box
from shapely.ops import linemerge, substring, unary_union

ROW, LENGTH, JOINT = .50, (.45, 1.25), .030      # tiles: width of a row, shortest and longest tile, joint width [m]
GROOVE = .012                                     # how much lower the joints lie than the tiles [m]
CURB_W, CURB_ROUND = .24, .085                   # curb stones: width, radius of their rounded top edges [m]
STONE, SEAM = 1.2, .025                          # curb stones: length, gap between two stones [m]
SPECKS, SPECK = 22, (.018, .050)                 # asphalt grains: number per square meter, smallest and largest size [m]


def lines_of(g):
    """The lines in a shapely geometry of any type, leaving out pieces shorter than 0.3 m."""
    if g.geom_type == "LineString":
        return [g] if g.length > .3 else []
    return [q for p in getattr(g, "geoms", []) for q in lines_of(p)]


def even(line, step=.15, window=5):
    """The points of a line, spaced `step` meters apart and smoothed with a moving average over `window` points, to
    remove the small kinks where pieces of the map meet. Closed lines stay closed."""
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
    """Unit vectors perpendicular to a line of points p (n x 2), pointing to its left."""
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
    return np.column_stack([-t[:, 1], t[:, 0]])


def inward(p, area):
    """Unit vectors perpendicular to the line p, pointing to the side where `area` lies."""
    n = normals(p)
    side = [shapely.contains_xy(area, *(p + s * .12 * n).T).mean() for s in (1, -1)]
    return n if side[0] >= side[1] else -n


class Curb:
    """Curb stones along the edge of a walkway: a rounded profile swept along the edge, cut into stones."""
    def __init__(self, edges, paved, top):
        """edges: the lines along which the curb runs; paved: the walkway, to find on which side of the edges the
        stones lie; top: the height of the curb's top [m]."""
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
        # the cross section of a stone, from one foot over the rounded top to the other
        r, w = CURB_ROUND, CURB_W / 2
        a = np.linspace(np.pi, np.pi / 2, 5)
        left = np.column_stack([-w + r + r * np.cos(a), top - r + r * np.sin(a)])
        self.profile = np.vstack([[-w, -.05], left, left[::-1] * (-1, 1), [w, -.05]])

    def mesh(self, x0, x1, y0, y1):
        """The stones inside the block as one mesh, or None. Stones crossing its edge are cut off there."""
        area, points, faces, n, k = box(x0, y0, x1, y1), [], [], 0, len(self.profile)
        b = self.box
        for i in np.flatnonzero((b[:, 2] > x0) & (b[:, 0] < x1) & (b[:, 3] > y0) & (b[:, 1] < y1)):
            whole = b[i, 0] > x0 + .2 and b[i, 2] < x1 - .2 and b[i, 1] > y0 + .2 and b[i, 3] < y1 - .2
            for s in [self.stones[i]] if whole else lines_of_any(self.stones[i].intersection(area)):
                p = np.asarray(s.coords)[:, :2]
                p = p[np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-4]]
                if len(p) < 2:
                    continue
                q = p[:, None] + normals(p)[:, None] * self.profile[None, :, :1]     # the profile at every point
                if not whole:
                    q = np.clip(q, (x0, y0), (x1, y1))
                z = np.broadcast_to(self.profile[:, 1], (len(p), k))
                points.append(np.dstack([q, z]).reshape(-1, 3))
                g = n + np.arange(len(p) * k).reshape(len(p), k)
                f = np.stack([g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]], -1).reshape(-1, 4)
                faces += [np.column_stack([np.full(len(f), 4), f]).ravel(), [k, *g[0]], [k, *g[-1][::-1]]]   # sides, ends
                n += len(p) * k
        return pv.PolyData(np.vstack(points), np.hstack(faces)) if points else None


def lines_of_any(g):
    """Like lines_of, but keeps pieces down to 1 cm (for stones cut at the block's edge)."""
    return [g] if g.geom_type == "LineString" and g.length > .01 else [q for p in getattr(g, "geoms", []) for q in lines_of_any(p)]


class Tiles:
    """Walkway tiles: rows parallel to the curb, tiles of random length, joints between them a little lower.
    Corners the rows do not reach are filled with straight rows. Tiles come in three shades, mostly the first."""
    def __init__(self, edges, inner, solid, low, top):
        """edges: the curb side of the walkway, along which the rows run; inner: the area to pave;
        solid: a function (shape, z0, z1) -> mesh that makes a flat shape into a block; low, top: the heights of the
        bottom and top of a tile [m]."""
        self.solid, self.low, self.top = solid, low, top
        rng, shapes = np.random.default_rng(5), []
        lines = [even(s) for s in lines_of(linemerge(edges) if edges.geom_type != "LineString" else edges)]
        near = unary_union([LineString(p) for p in lines])
        for p in lines:
            nrm, s = inward(p, inner.buffer(CURB_W + .1)), np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]

            def at(a, d):
                """Points a meters along the edge and d meters into the walkway."""
                return np.column_stack([np.interp(a, s, p[:, i] + d * nrm[:, i]) for i in (0, 1)])
            cuts = None
            for row in range(int(8 / ROW)):              # rows up to 8 m from the curb
                d0 = CURB_W + row * ROW
                cuts = random_cuts(rng, s[-1], cuts)
                a0, a1 = np.clip(cuts[:-1] + JOINT / 2, 0, s[-1]), np.clip(cuts[1:] - JOINT / 2, 0, s[-1])
                u, v = d0 + JOINT / 2, d0 + ROW - JOINT / 2
                q = shapely.polygons(np.stack([at(a0, u), at(a1, u), at(a1, v), at(a0, v)], 1))
                c = shapely.centroid(q)
                ok = shapely.is_valid(q) & (shapely.area(q) > .01) & shapely.intersects(q, inner)
                # keep tiles that are valid, inside the walkway, and still in their row where edges come together
                ok &= np.abs(shapely.distance(c, near) - (u + v) / 2) < .08
                shapes.append(q[ok])
        # what the rows do not reach (wide corners, far from the curb): straight rows along x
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
        self.tone = rng.choice(3, len(q), p=(.55, .27, .18))     # which of the three shades each tile has
        self.made = [solid(g, low, top) for g in q]               # every tile as a block, built once

    def mesh(self, x0, x1, y0, y1):
        """The tiles inside the block: one mesh (or None) per shade. Tiles crossing the block's edge are cut there."""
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
    """Where the tiles of a row of `length` meters end, at random tile lengths. The joints keep at least 14 cm away
    from the joints of the row before, as in a real running bond."""
    out = [-rng.uniform(0, LENGTH[0])]
    while out[-1] < length:
        options = out[-1] + rng.uniform(*LENGTH, 12)
        gap = np.full(12, 1.) if before is None else np.abs(options[:, None] - before).min(1)
        good = np.flatnonzero(gap > .14)
        out.append(options[good[0] if len(good) else gap.argmax()])
    return np.array(out)


def joined(parts):
    """Many small meshes as one, much faster than pv.merge; None for none."""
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
    """Small irregular grains on the asphalt, each a four-cornered flat shape, scattered at random over `road`."""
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
        """The grains inside the block, at height z, as one mesh, or None."""
        x, y = self.p.T
        m = SPECK[1] * 1.3
        k = (x > x0 + m) & (x < x1 - m) & (y > y0 + m) & (y < y1 - m)
        q = (self.p[k][:, None] + self.shape[k]).reshape(-1, 2)
        n = int(k.sum())
        if n == 0:
            return None
        return pv.PolyData(np.column_stack([q, np.full(len(q), z)]),
                           np.column_stack([np.full(n, 4), np.arange(4 * n).reshape(-1, 4)]).ravel())
