"""Simplified single-color 3D models of the EZ10 shuttle and the Nissan Navara pickup.
Origin: body center on the ground, x forward, y left, z up [m]."""
import os
import numpy as np
import colors
import pyvista as pv
import shapely
from shapely.geometry import LineString, Point, Polygon, box

H = 0.02                                   # grid step of the body surface


def sd(poly, u, v):
    """Signed distance to a 2D polygon on the grid u x v (negative inside)."""
    U, V = np.meshgrid(u, v, indexing="ij")
    p = shapely.points(U.ravel(), V.ravel())
    d = shapely.distance(poly.exterior, p)
    return np.where(shapely.contains(poly, p), -d, d).reshape(U.shape)


def smax(a, b, k):
    """Maximum with a rounded edge of size k."""
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.maximum(a, b) + h * h * k / 4


def rounded(poly, r):
    return poly.buffer(-r).buffer(r, quad_segs=16)


def solid(side, top, front, x, y, z, k):
    """The body whose side (x, z), top (x, y) and front (y, z) outlines are given."""
    s, t, f = sd(side, x, z)[:, None, :], sd(top, x, y)[:, :, None], sd(front, y, z)[None]
    return smax(smax(s, t, k), f, k)


def surface(d, x, y, z):
    g = pv.ImageData(dimensions=d.shape, spacing=(H, H, H), origin=(x[0], y[0], z[0]))
    g["d"] = d.ravel(order="F")
    m = g.contour([0.0], scalars="d", method="flying_edges")
    m = m.compute_normals(auto_orient_normals=True, split_vertices=False)
    return m


def inside(poly, u, v):
    """1 inside the polygon, 0 outside, blended over one grid step."""
    p = shapely.points(u, v)
    d = shapely.distance(poly.exterior, p)
    return np.clip(0.5 - np.where(shapely.contains(poly, p), -d, d) / H, 0, 1)


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def paint(mesh, color, layers):
    c = np.tile(rgb(color), (mesh.n_points, 1))
    for weight, layer_color in layers:
        c += weight[:, None] * (rgb(layer_color) - c)
    mesh["rgb"] = c.astype(np.uint8)
    return mesh


def wheels(axles, half_width, r, w, spokes=0, rim=colors.HUB, spoke=colors.RIM):
    """Tyre, rim and hub; with `spokes`, a dark rim with that many light spokes, like alloy wheels."""
    out = []
    for ax in axles:
        for s in (-1, 1):
            c = s * (half_width - w / 2 - 0.01)
            tyre = pv.Cylinder(center=(ax, c, r), direction=(0, 1, 0), radius=r, height=w, resolution=64)
            disc = pv.Cylinder(center=(ax, c + s * 0.006, r), direction=(0, 1, 0), radius=0.62 * r, height=w, resolution=64)
            hub = pv.Cylinder(center=(ax, c + s * 0.012, r), direction=(0, 1, 0), radius=0.16 * r, height=w, resolution=32)
            out += [(tyre, colors.TYRE), (disc, rim if spokes else colors.RIM), (hub, colors.HUB)]
            for k in range(spokes):
                a = 2 * np.pi * k / spokes
                bar = pv.Box((-.035, .035, c + s * .012 - w / 2, c + s * .012 + w / 2, .14 * r, .60 * r))
                out.append((bar.rotate_y(np.degrees(a), point=(0, 0, 0)).translate((ax, 0, r)), spoke))
    return out


def carve_arches(d, axles, r, wheel_r, depth_from, x, y, z):
    X, Z = np.meshgrid(x, z, indexing="ij")
    Y = np.abs(y)[None, :, None]
    for ax in axles:
        arch = (np.hypot(X - ax, Z - wheel_r) - r)[:, None, :]
        d = np.maximum(d, -np.maximum(arch, depth_from - Y))
    return d


WINDOW_DEPTH = 0.06                         # how far the windows lie inside the body


def recess(d, outline, where, face=None):
    """Sinks a window into the body: `outline` its signed distance, `where` the side it is on,
    `face` the signed distance to the face it lies in (default: the whole body)."""
    face = d if face is None else face
    return np.maximum(d, -np.maximum(np.maximum(outline, where), -(face + WINDOW_DEPTH)))


def split(mesh):
    n, p = mesh.point_data["Normals"], mesh.points
    sideways = np.abs(n[:, 1]) > 0.6
    return p, n, sideways



def plate(shape, t):
    """A flat shape in (u, v) as a solid t thick along w: [points (u, v, w)], faces."""
    pts, faces, n = [], [], 0
    for p in getattr(shape, "geoms", [shape]):
        if p.is_empty or p.area < 1e-6:
            continue
        for tri in shapely.constrained_delaunay_triangles(p).geoms:
            c = np.asarray(shapely.geometry.polygon.orient(tri).exterior.coords)[:3, :2]
            for w in (0, t):
                pts.append(np.column_stack([c, np.full(3, w)]))
                faces.append([3, n, n + 1, n + 2])
                n += 3
        for r in [p.exterior, *p.interiors]:
            c = np.asarray(r.coords)[:, :2]
            for a, b in zip(c[:-1], c[1:]):
                pts.append(np.array([[*a, 0], [*b, 0], [*b, t], [*a, t]]))
                faces.append([4, n, n + 1, n + 2, n + 3])
                n += 4
    return np.vstack(pts), np.hstack(faces)


def layer(shape, t, place):
    """A plate t thick laid on a body face: place(u, v, w) -> (x, y, z)."""
    p, f = plate(shape, t)
    return pv.PolyData(np.column_stack(place(p[:, 0], p[:, 1], p[:, 2])), f).compute_normals(
        split_vertices=True, feature_angle=30)


class Surface:
    """Where a body made by `solid` ends, seen from outside along each axis, to lay parts on. Between grid
    points the crossing is interpolated; where a line misses the body, the nearest place it hits counts."""

    def __init__(self, d, x, y, z):
        from scipy.ndimage import distance_transform_edt
        self.o = (x[0], y[0], z[0])
        axes = (x, y, z)

        def far(axis, high):
            a = np.moveaxis(d, axis, -1)
            n = a.shape[-1]
            inside = a <= 0
            hit = inside.any(-1)
            i = (n - 1 - np.argmax(inside[..., ::-1], -1)) if high else np.argmax(inside, -1)
            j = np.clip(i + (1 if high else -1), 0, n - 1)
            di = np.take_along_axis(a, i[..., None], -1)[..., 0]
            dj = np.take_along_axis(a, j[..., None], -1)[..., 0]
            f = np.where(dj > di, di / np.where(dj - di == 0, 1, dj - di), 0)
            pos = axes[axis][0] + i * H + (1 if high else -1) * np.clip(-f, 0, 1) * H
            near = distance_transform_edt(~hit, return_distances=False, return_indices=True)
            return pos[tuple(near)]

        self.maps = {"front": far(0, True), "rear": far(0, False), "left": far(1, True), "right": far(1, False),
                     "top": far(2, True)}

    def at(self, which, u, v):
        """The coordinate of the surface [m] at (u, v): (y, z) for front/rear, (x, z) for sides, (x, y) for top."""
        from scipy.ndimage import map_coordinates
        axis = {"front": 0, "rear": 0, "left": 1, "right": 1, "top": 2}[which]
        uo, vo = [o for k, o in enumerate(self.o) if k != axis]
        return map_coordinates(self.maps[which], [(np.asarray(u) - uo) / H, (np.asarray(v) - vo) / H],
                               order=1, mode="nearest")


def shuttle(color=colors.SHUTTLE, glass=colors.SHUTTLE_WINDOWS):
    """EasyMile EZ10: 4.05 x 1.892 m (params/vehicle.yaml), wheelbase 2.80 m; height estimated.
    The same at both ends (it drives both ways); the sliding door on the right, as in photos."""
    L, W, HT, R = 4.05, 1.892, 2.62, 0.31
    x, y, z = np.arange(-2.2, 2.2, H), np.arange(-1.1, 1.1, H), np.arange(0.1, 3.0, H)
    h = L / 2
    half = [(h - .09, .24), (h, .60), (h, .95), (h - .07, 1.35), (h - .29, HT)]
    side = rounded(Polygon(half + [(-a, b) for a, b in half[::-1]]), 0.10)
    top = rounded(box(-h, -W / 2, h, W / 2), 0.24)
    half = [(W / 2, .24), (W / 2, 1.3), (W / 2 - .09, HT)]
    front = rounded(Polygon(half + [(-a, b) for a, b in half[::-1]]), 0.08)
    d = solid(side, top, front, x, y, z, 0.08)
    pod = solid(rounded(box(-1.0, 2.4, 1.0, 2.80), .08), rounded(box(-1.0, -.6, 1.0, .6), .14),
                rounded(box(-.6, 2.4, .6, 2.80), .08), x, y, z, 0.06)
    d = carve_arches(np.minimum(d, pod), (-1.4, 1.4), 0.38, R, 0.62, x, y, z)
    surf = Surface(d, x, y, z)                   # the outside before windows and door sink in, to lay parts on
    # side windows: two beside the door on the right, three on the left
    panes = [(-1.55, -.66), (.66, 1.55)]
    wins = [rounded(Polygon([(a, 1.12), (b, 1.12), (b - .1 * (b > 0), 2.30), (a + .1 * (a < 0), 2.30)]), .10) for a, b in panes]
    mid = rounded(box(-.55, 1.12, .55, 2.30), .10)
    door = box(-.60, .46, .60, 2.36)
    right, left = (y < 0)[None, :, None], (y > 0)[None, :, None]
    sides = (.6 - np.abs(y))[None, :, None]
    for w in wins:
        d = recess(d, sd(w, x, z)[:, None, :], sides)
    d = recess(d, sd(mid, x, z)[:, None, :], np.where(left, sides, 1.))
    d = np.maximum(d, -np.maximum(np.maximum(sd(door, x, z)[:, None, :], np.where(right, sides, 1.)), -(d + .03)))
    shield = rounded(Polygon([(-.76, 1.50), (.76, 1.50), (.70, 2.38), (-.70, 2.38)]), .10)
    d = recess(d, sd(shield, y, z)[None], (1.5 - np.abs(x))[:, None, None])
    m = surface(d, x, y, z)
    p, n, sideways = split(m)
    ax, ay, pz = np.abs(p[:, 0]), np.abs(p[:, 1]), p[:, 2]
    rside, lside = sideways * (p[:, 1] < 0), sideways * (p[:, 1] > 0)
    end = ~sideways * (ax > 1.5)
    w_side = sum(inside(w, p[:, 0], pz) for w in wins) * sideways + inside(mid, p[:, 0], pz) * lside
    in_door = inside(door, p[:, 0], pz) * rside
    leaf = inside(box(-.55, .52, -.015, 2.30), p[:, 0], pz) + inside(box(.015, .52, .55, 2.30), p[:, 0], pz)
    w_end = inside(shield, p[:, 1], pz) * end
    # the black panel under the windscreen, its amber lamps and the light line along its curved lower edge
    panel_shape = Polygon([(-.80, 1.44), (.80, 1.44), (.80, 1.12)] + [(.80 * np.cos(a), 1.12 - .14 * np.sin(a)) for a in np.linspace(0, np.pi, 24)] + [(-.80, 1.12)])
    panel = inside(panel_shape, p[:, 1], pz) * end
    amber = inside(box(.70, 1.08, .76, 1.38), ay, pz) * end
    line = (np.abs(pz - (1.12 - .14 * np.sqrt(np.clip(1 - (p[:, 1] / .8) ** 2, 0, 1)) - .025)) < .012) * (ay < .62) * end
    lamp = (np.hypot(ay - .66, pz - .78) < .055) * end
    sensors = inside(box(.40, .52, .58, .62), ay, pz) * end
    belt = (np.abs(pz - .97) < .010) * (~in_door.astype(bool)) * (ax < 2.05)
    reflector = inside(box(-.45, .48, .45, .52), p[:, 0], pz) * rside * 0
    sill = inside(box(-.42, .30, .42, .36), p[:, 0], pz) * rside
    front_l, rear_l = lamp * (p[:, 0] > 0), lamp * (p[:, 0] < 0)
    dark = colors.SHUTTLE_PANEL
    paint(m, color, [(belt.astype(float), colors.SHUTTLE_SEAMS), (in_door, dark), (leaf * rside, glass),
                     (w_side, glass), (w_end, glass), (panel, dark), (amber, colors.SHUTTLE_AMBER),
                     (line.astype(float), colors.HEADLIGHT), (sensors, colors.SENSOR),
                     (sill, colors.SHUTTLE_REFLECTOR), (reflector, colors.SHUTTLE_REFLECTOR),
                     (front_l.astype(float), colors.HEADLIGHT), (rear_l.astype(float), colors.TAILLIGHT)])
    lidars = []
    for s in (-1, 1):                              # on the roof, clear of its rounded edge
        top = float(surf.at("top", [s * (h - .55)], [0.])[0])
        lidars += [(pv.Cylinder(center=(s * (h - .55), 0, top + .07), direction=(0, 0, 1), radius=.075, height=.16,
                                resolution=24), colors.SENSOR),
                   (pv.Cylinder(center=(s * (h - .55), 0, top + .01), direction=(0, 0, 1), radius=.10, height=.04,
                                resolution=24), color)]
    return [(m, None)] + lidars + shuttle_layers(h, W, HT, R, door, wins, mid, shield, panel_shape, color, surf) \
        + wheels((-1.4, 1.4), W / 2, R, 0.20, spokes=5)


def shuttle_layers(h, W, HT, R, door, wins, mid, shield, panel_shape, color, surf):
    """The parts that stand out of the shuttle body, as layers on its faces."""
    dark, sensor = colors.SHUTTLE_PANEL, colors.SENSOR
    out = []

    def on_end(shape, t, c, s, sink=.006):
        f = "front" if s > 0 else "rear"
        out.append((layer(shape, t, lambda u, v, w: (surf.at(f, u, v) + s * (w - sink), u, v)), c))

    def on_side(shape, t, c, s, sink=.006):
        f = "left" if s > 0 else "right"
        out.append((layer(shape, t, lambda u, v, w: (u, surf.at(f, u, v) + s * (w - sink), v)), c))

    curve = [(.80 * np.cos(a), 1.12 - .14 * np.sin(a)) for a in np.linspace(0, np.pi, 32)]
    edge = LineString([(.80, 1.44), (.80, 1.12)] + curve + [(-.80, 1.12), (-.80, 1.44)])
    for s in (-1, 1):
        lamp = colors.HEADLIGHT if s > 0 else colors.TAILLIGHT
        on_end(shield.buffer(.06).difference(shield.buffer(-.035)), .022, dark, s)                       # windscreen frame
        on_end(panel_shape, .028, dark, s)                                                  # black panel
        on_end(LineString(curve[4:-4]).buffer(.016).difference(panel_shape), .040, colors.HEADLIGHT, s)
        on_end(edge.buffer(.012).difference(panel_shape.buffer(-.004)), .034, colors.SENSOR, s)
        for k in (-1, 1):
            on_end(box(k * .78, 1.10, k * .70, 1.40) if k > 0 else box(-.78, 1.10, -.70, 1.40), .045, colors.SHUTTLE_AMBER, s)
            on_end(Point(k * .66, .80).buffer(.06, quad_segs=8), .035, lamp, s, sink=.0)
            on_end(Point(k * .66, .80).buffer(.075, quad_segs=8), .02, dark, s)
            on_end(box(min(k * .40, k * .58), .40, max(k * .40, k * .58), .50), .095, sensor, s)
            on_end(box(min(k * .80, k * .92), .58, max(k * .80, k * .92), .80), .09, sensor, s)   # corner sensor pods
        on_end(rounded(box(-.92, .27, .92, .64), .02), .075, color, s)                     # bumper
        on_end(box(-.84, .25, .84, .29), .085, sensor, s)                                   # its dark lower lip
        on_end(box(-.55, 2.31, .12, 2.335), .03, sensor, s)                                 # wiper
    # right side: door frame, door handles, step with reflector
    on_side(door.buffer(.045, join_style="mitre").difference(door.buffer(-.03, join_style="mitre")), .028, dark, -1)
    on_side(box(-.012, .52, .012, 2.30), .012, dark, -1)
    for k in (-1, 1):
        on_side(box(k * .06 - .012, 1.05, k * .06 + .012, 1.25), .03, colors.SENSOR, -1)
    on_side(box(-.62, .30, .62, .44), .07, color, -1)
    on_side(box(-.45, .35, .45, .39), .075, colors.SHUTTLE_REFLECTOR, -1)
    # window frames, both sides
    for s in (-1, 1):
        for w in wins + ([mid] if s > 0 else []):
            on_side(w.buffer(.04).difference(w.buffer(-.03)), .016, dark, s)
        for ax in (-1.4, 1.4):                                                              # wheel arch rims
            ring = Point(ax, R).buffer(.46, quad_segs=24).difference(Point(ax, R).buffer(.39, quad_segs=24))
            rim = ring.intersection(box(ax - .6, R - .02, ax + .6, 1))     # on the flat side: the arch is cut out
            out.append((layer(rim, .03, lambda u, v, w: (u, s * (W / 2 + w - .008), v)), colors.SHUTTLE_SEAMS))
        on_side(box(-.98, .30, .98, .34) if s > 0 else box(-.98, .30, -.62, .34).union(box(.62, .30, .98, .34)),
                .02, colors.SHUTTLE_SEAMS, s)                                               # sill line
        on_side(box(-1.75, .70, -1.62, .76), .02, colors.SHUTTLE_AMBER, s)                  # side markers
        on_side(box(1.62, .70, 1.75, .76), .02, colors.SHUTTLE_AMBER, s)
    # roof: a cap on the pod and a vent
    on_top = lambda shape, t, c, base=0.: out.append((layer(shape, t, lambda u, v, w: (u, v, surf.at("top", u, v) + base + w - .006)), c))
    on_top(rounded(box(-.90, -.50, .90, .50), .12), .03, color)
    on_top(rounded(box(-.35, -.26, -.05, .26), .05), .06, colors.SHUTTLE_SEAMS, base=.024)
    return out


def pickup_made(color=colors.CAR, glass=colors.CAR_WINDOWS):
    """Nissan Navara D23 double cab: 5.33 x 1.85 m (preprocessing/recordings/pipeline.py);
    wheelbase 3.15 m and height 1.84 m from general knowledge, the shape by eye."""
    L, W, R = 5.33, 1.85, 0.375
    x, y, z = np.arange(-2.8, 2.8, H), np.arange(-1.15, 1.15, H), np.arange(0.2, 2.0, H)
    h = L / 2
    axles = (-1.42, 1.73)
    side = rounded(Polygon([(h - .12, .40), (h, .52), (h, .80), (h - .07, 1.00), (h - .30, 1.10),
                            (1.15, 1.20), (-h + .02, 1.20), (-h, .62), (-h + .1, .50),
                            (-1.8, .42)]), .02)
    top = rounded(box(-h, -W / 2, h, W / 2), 0.09)
    lower = rounded(Polygon([(.86, .40), (W / 2, .62), (W / 2, .95), (.87, 1.24),
                             (-.87, 1.24), (-W / 2, .95), (-W / 2, .62), (-.86, .40)]), .02)
    d = solid(side, top, lower, x, y, z, 0.03)
    bed = np.maximum(np.maximum(np.maximum(x - (-1.08), -2.54 - x)[:, None, None],
                                (np.abs(y) - .74)[None, :, None]), (0.87 - z)[None, None, :])
    d = np.maximum(d, -bed)
    cab_side = rounded(Polygon([(1.30, 1.00), (1.22, 1.17), (.42, 1.76), (.05, 1.84), (-.45, 1.83),
                                (-.82, 1.76), (-1.02, 1.15), (-1.02, 1.00)]), .02)
    cab_top = rounded(box(-1.04, -W / 2, 1.32, W / 2), 0.04)
    cab_front = rounded(Polygon([(.88, 1.0), (.87, 1.18), (.66, 1.84), (-.66, 1.84), (-.87, 1.18),
                                 (-.88, 1.0)]), .03)
    d = np.minimum(d, solid(cab_side, cab_top, cab_front, x, y, z, 0.03))
    d = carve_arches(d, axles, 0.46, R, 0.60, x, y, z)
    f_win = rounded(Polygon([(1.00, 1.24), (.40, 1.69), (.16, 1.74), (.16, 1.24)]), .03)
    r_win = rounded(Polygon([(.07, 1.24), (.07, 1.75), (-.42, 1.75), (-.74, 1.69), (-.86, 1.24)]), .03)
    screen = rounded(Polygon([(-.76, 1.23), (.76, 1.23), (.61, 1.73), (-.61, 1.73)]), .04)
    for w in (f_win, r_win):
        d = recess(d, sd(w, x, z)[:, None, :], (.5 - np.abs(y))[None, :, None],
                   sd(cab_front, y, z)[None])
    ends = np.minimum(.3 - x, x + .75)[:, None, None]             # windscreen and rear window
    d = recess(d, sd(screen, y, z)[None], ends, sd(cab_side, x, z)[:, None, :])
    m = surface(d, x, y, z)
    p, n, sideways = split(m)
    sideways = np.abs(n[:, 1]) > 0.75
    g = (inside(f_win, p[:, 0], p[:, 2]) + inside(r_win, p[:, 0], p[:, 2])) * sideways
    sc = inside(screen, p[:, 1], p[:, 2]) * ~sideways * (((p[:, 0] > .3) & (p[:, 0] < 1.25) & (n[:, 0] > .25))
                                                         | ((p[:, 0] < -.75) & (p[:, 0] > -1.07)))
    ay = np.abs(p[:, 1])
    nose, tail = (p[:, 0] > 2.3) * ~sideways, (p[:, 0] < -2.55)
    grille = inside(rounded(box(-.46, .66, .46, .94), .05), p[:, 1], p[:, 2]) * nose
    lamp = inside(rounded(box(.54, .78, .86, .95), .03), ay, p[:, 2]) * nose
    rear = inside(rounded(box(.76, .78, .95, 1.12), .03), ay, p[:, 2]) * tail
    door = ((np.abs(p[:, 0] - .115) < .012) | (np.abs(p[:, 0] + .93) < .012)
            | (np.abs(p[:, 0] - 1.12) < .012)) * sideways * (p[:, 2] > .55) * (p[:, 2] < 1.2)
    dark = colors.CAR_SEAMS
    inbed = ((p[:, 0] < -1.07) & (p[:, 0] > -2.55) & (ay < .745) & (p[:, 2] < 1.15)
             & (p[:, 2] > .7) & (n[:, 2] > -.2))
    paint(m, color, [(g, glass), (sc, glass), (door.astype(float), dark), (grille, glass),
                     (inbed * .45, glass), (lamp, colors.HEADLIGHT), (rear, colors.TAILLIGHT)])
    return [(m, None)] + pickup_layers(h, W, axles, R, color, Surface(d, x, y, z)) \
        + wheels(axles, W / 2, R, 0.24, spokes=6, rim=colors.TYRE, spoke=colors.CAR_TRIM)


def tube(points, r, c):
    return pv.Spline(np.asarray(points, float), 40).tube(radius=r, n_sides=12, capping=True), c


def pickup_layers(h, W, axles, R, color, surf):
    """The parts that stand out of the pickup body, after photos of the Navara PRO-4X: grille, lamps,
    bumpers, wheel arch flares, side steps, roof rails and a sport bar behind the cab."""
    black, trim, lamp = colors.SHUTTLE_PANEL, colors.CAR_TRIM, colors.HEADLIGHT
    out = []

    def on_front(shape, t, c, s=1, sink=.006):
        f = "front" if s > 0 else "rear"
        out.append((layer(shape, t, lambda u, v, w: (surf.at(f, u, v) + s * (w - sink), u, v)), c))

    def on_side(shape, t, c, s, sink=.006):
        f = "left" if s > 0 else "right"
        out.append((layer(shape, t, lambda u, v, w: (u, surf.at(f, u, v) + s * (w - sink), v)), c))

    # front: grille with bars, angular headlamps, dark lower bumper, fog lamp pockets, tow hooks
    on_front(box(-.47, .60, .47, .99), .035, black)
    for z in np.arange(.66, .96, .075):
        on_front(box(-.43, z, .43, z + .02), .05, trim)
    on_front(box(-.47, .97, .47, 1.00).union(box(-.50, .60, -.47, 1.00)).union(box(.47, .60, .50, 1.00)), .05, trim)
    for k in (-1, 1):
        head = Polygon([(k * .52, .86), (k * .80, .90), (k * .80, .985), (k * .52, .985)])
        on_front(head.buffer(.02, join_style="mitre"), .025, black)
        on_front(head, .04, lamp)
        on_front(box(min(k * .66, k * .80), .58, max(k * .66, k * .80), .74), .03, black)
        on_front(box(min(k * .55, k * .62), .43, max(k * .55, k * .62), .49), .10, colors.CAR_HOOK)
    on_front(box(-.90, .40, .90, .56), .07, black)
    on_front(box(-.42, .36, .42, .42), .11, trim)                                           # skid plate
    # rear: tail lamps, dark bumper, tailgate handle
    for k in (-1, 1):
        on_front(box(min(k * .72, k * .88), .84, max(k * .72, k * .88), 1.16), .035, colors.TAILLIGHT, s=-1)
    out.append((pv.Box((-h - .07, -h + .12, -.90, .90, .46, .62)), black))
    on_front(box(-.14, 1.06, .14, 1.11), .025, black, s=-1)
    # both sides: wheel arch flares, side step, door handles, B pillar, fender light, black mirrors
    for s in (-1, 1):
        for ax in axles:
            ring = Point(ax, R).buffer(.56, quad_segs=24).difference(Point(ax, R).buffer(.47, quad_segs=24))
            flare = ring.intersection(box(ax - .7, R - .05, ax + .7, 1.2))
            out.append((layer(flare, .06, lambda u, v, w: (u, s * (W / 2 + w - .01), v)), black))
        out.append((pv.Box((-.98, 1.12, s * .78 - .14, s * .78 + .14, .36, .42)).translate((0, s * .06, 0)), black))
        for x in (-.32, .82):
            on_side(box(x - .08, 1.10, x + .08, 1.14), .03, black, s)
        on_side(box(.08, 1.24, .15, 1.74), .015, black, s)
        on_side(box(1.80, .96, 1.90, 1.00), .02, colors.SHUTTLE_AMBER, s)
        out.append((pv.Box((.86, 1.00, s * .93 - .10, s * .93 + .10, 1.20, 1.36)), black))
        out.append((pv.Box((.92, .98, s * .88 - .02, s * .88 + .02, 1.16, 1.24)), black))
        # roof rail on two feet
        xs = np.linspace(-.66, .24, 12)
        roof = surf.at("top", xs, np.full_like(xs, s * .56))
        out.append(tube(np.column_stack([xs, np.full_like(xs, s * .56), roof + .07]), .022, black))
        for x in (xs[0], xs[-1]):
            top = float(surf.at("top", [x], [s * .56])[0])
            out.append((pv.Box((x - .03, x + .03, s * .56 - .03, s * .56 + .03, top - .01, top + .08)), black))
        # sport bar: a hoop from the bed sides, leaning back to the cab
        out.append(tube([(-1.55, s * .76, 1.20), (-1.35, s * .74, 1.55), (-1.18, s * .70, 1.74)], .035, black))
    out.append(tube([(-1.18, -.70, 1.74), (-1.17, 0, 1.76), (-1.18, .70, 1.74)], .035, black))
    out.append((pv.Box((-1.21, -1.15, -.72, .72, 1.40, 1.47)), black))
    return out


def child(walked, pace, color=colors.CAR):
    """A child of 1.2 m looking to +x, as one mesh; walked: distance so far [m], pace: 0 standing, 1 walking."""
    swing = np.sin(2 * np.pi * walked / 1.0) * pace
    parts = [pv.ParametricEllipsoid(.12, .145, .24).translate((0, 0, .74)), pv.Sphere(radius=.135, center=(.01, 0, 1.08)),
             pv.Cylinder(center=(0, 0, .95), direction=(0, 0, 1), radius=.05, height=.14)]

    def limb(top, length, r, angle):
        m = pv.Capsule(center=(0, 0, -length / 2), direction=(0, 0, 1), radius=r, cylinder_length=length - 2 * r)
        return m.rotate_y(angle).translate(top)
    for s in (-1, 1):
        parts.append(limb((0, s * .075, .60), .60, .062, 28 * swing * s))
        parts.append(limb((0, s * .175, .90), .40, .042, -34 * swing * s))
    m = pv.merge([p.extract_surface(algorithm=None).triangulate() for p in parts]).extract_surface(algorithm=None)
    m.clear_data()
    m.points[:, 2] -= m.points[:, 2].min()
    m["rgb"] = np.tile(rgb(color).astype(np.uint8), (m.n_points, 1))
    m.field_data["smooth"] = [1]
    return m


# the downloaded Nissan Frontier 2004 model (assets/frontier_raw.npz, from blender/import_model.py):
# interior left out, materials to the flat colors, scaled to the Navara's length, x forward, y left
FRONTIER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "frontier_raw.npz")
INTERIOR = ("banco", "carpete", "cores", "leather", "tablero", "farol", "vwpassat", "white.002", "Matte__FFFFFFFF|",
            "farosv2__trans_FL_", "farosv2__trans_FR_", "Matte__FF050505", "Matte__FF555555")


def frontier_color(name):
    obj, mat = name.split("|")
    if obj in ("vehiclegeneric256__spec_.004", "vehiclegeneric256__spec_.011", "siyah"):   # bed and tailgate inside
        return colors.CAR
    if "Solar_Eclipse" in mat:
        return colors.CAR
    if mat.startswith("Matte_Black"):
        return colors.TYRE
    if "Aluminum_Polished" in mat:
        return colors.RIM
    if "Emissive" in mat or "Grey_#4" in mat:
        return colors.HEADLIGHT
    if "Gloss_Red" in mat or "faro21" in mat:
        return colors.TAILLIGHT
    if "Gloss_Grey" in mat:
        return colors.CAR_WINDOWS
    if "FFFFFFFF" in mat:
        return "#d9d9d6"
    return colors.SHUTTLE_PANEL


def frontier(keep=1.0):
    """The pickup from the downloaded model; keep < 1 thins out its triangles to that share."""
    z = np.load(FRONTIER)
    n = len([k for k in z.files if k.startswith("tri")])
    groups = {}
    for i in range(n):
        name = str(z[f"name{i}"])
        if any(name.startswith(p) or p in name for p in INTERIOR):
            continue
        groups.setdefault(frontier_color(name), []).append(z[f"tri{i}"])
    k = 5.33 / (2.57 + 2.72)
    out = []
    for c, tris in groups.items():
        t = np.concatenate(tris).astype(float)
        p = t.reshape(-1, 3)
        p = np.column_stack([(p[:, 1] + .075) * k, -p[:, 0] * k, p[:, 2] * k])
        faces = np.hstack([np.full((len(t), 1), 3), np.arange(len(p)).reshape(-1, 3)]).ravel()
        m = pv.PolyData(p, faces).clean(tolerance=1e-5)
        m = pv.PolyData(m.points, faces=m.faces)                   # triangles only: clean leaves lines of flat ones
        if keep < 1 and m.n_cells > 400:
            m = m.decimate(1 - keep)
        out.append((m.compute_normals(split_vertices=True, feature_angle=35), c))
    return out


def pickup():
    """The other road user: the handmade Navara (the downloaded Frontier cannot be shared)."""
    return pickup_made()


def cyclist(color=colors.CAR):
    """A rider on a bicycle, 1.8 m long, looking to +x, origin between the wheels on the ground."""
    dark, R = colors.SHUTTLE_PANEL, .34
    out = []
    for x in (-.56, .56):
        tyre = pv.ParametricTorus(ringradius=R - .03, crosssectionradius=.03).rotate_x(90).translate((x, 0, R))
        out.append((tyre, dark))
    rear, front, crank, seat, head = (-.56, 0, R), (.56, 0, R), (-.05, 0, .32), (-.22, 0, .80), (.40, 0, .86)
    for a, b in ((rear, crank), (crank, head), (head, seat), (seat, rear), (crank, seat), (head, front),
                 ((-.30, 0, .86), (-.14, 0, .86)), ((.40, -.24, .96), (.40, .24, .96)), (head, (.40, 0, .96))):
        out.append((pv.Tube(pointa=a, pointb=b, radius=.022, n_sides=10, capping=True), color if b != (.40, 0, .96) and a != (.40, -.24, .96) else dark))
    # the rider, leaning to the handlebar
    body = [pv.ParametricEllipsoid(.13, .16, .30).rotate_y(35).translate((-.08, 0, 1.18)),
            pv.Sphere(radius=.12, center=(.14, 0, 1.52))]
    for s in (-1, 1):
        body.append(pv.Tube(pointa=(-.16, s * .10, .92), pointb=(-.02, s * .12, .62), radius=.055, n_sides=12, capping=True))
        body.append(pv.Tube(pointa=(-.02, s * .12, .62), pointb=(-.05, s * .12, .34), radius=.045, n_sides=12, capping=True))
        body.append(pv.Tube(pointa=(.02, s * .17, 1.36), pointb=(.40, s * .22, .97), radius=.04, n_sides=12, capping=True))
    out += [(b, color) for b in body]
    out.append((pv.Sphere(radius=.135, center=(.12, 0, 1.56)).clip(normal=(0, 0, -1), origin=(0, 0, 1.56)), dark))   # helmet
    return out
