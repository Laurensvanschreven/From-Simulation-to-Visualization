"""Props: everything that stands along the road.

- traffic signs, posts and traffic lights, built in code and placed where the OpenDRIVE map has them (roadside)
- trees, read from the OBJ files in assets/trees and scattered over the grass at random (trees)
- bus shelters and benches, built in code and placed at the bus stops listed in scene.PADS (bus_stop)

A prop is (mesh, (x, y)): a mesh with its own colors ("rgb"), built around its foot at the origin, and the place of
its foot in map coordinates. view.py moves it there and lets it pop in and out at the edge of the visible block.
The building blocks (boxes, tubes, plates) are simple, so new props are easy to add."""
import functools
import math
import os
import xml.etree.ElementTree as ET

import numpy as np
import pyvista as pv
import shapely
from shapely.geometry import Point, Polygon, box

import colors
import scene
from figures.draw.opendrive_marks import XODR_PATH, reference_line, to_local

FT = 0.3048                                  # meters per foot: some sizes in the map's names are in feet
TREES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "trees")   # the tree models (OBJ + MTL)
TREE_SIZE = 1.0                              # scale of the trees; 1 is as in the files (2.2 to 4.8 m tall)
TREE_SPACING, TREE_MARGIN = 4.2, 1.5         # least distance between trees, and from the edge of the grass [m]


def colored(mesh, color):
    """The mesh as triangles, all in one color, stored per point as "rgb" (so meshes can be merged)."""
    mesh = mesh.extract_surface(algorithm=None).triangulate() if not isinstance(mesh, pv.PolyData) else mesh.triangulate()
    mesh.clear_data()
    c = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    mesh["rgb"] = np.tile(np.array(c, np.uint8), (mesh.n_points, 1))
    return mesh


def tube(a, b, r, color):
    """A cylinder of radius r from point a to point b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return colored(pv.Cylinder(center=(a + b) / 2, direction=b - a, radius=r,
                               height=np.linalg.norm(b - a), resolution=20), color)


def plate(shape, x0, x1, color):
    """A flat shape, drawn as seen from the front (y to the right, z up), as a plate from x0 to x1 facing +x."""
    m = scene.prism(shape, x0, max(x1, x0 + .021))
    m.points = m.points[:, [2, 0, 1]]
    return colored(m, color)


def text(s, height):
    """The text s as a thin 3D mesh of the given height, centered at the origin, facing +x."""
    m = pv.Text3D(s, depth=.012, height=height)
    c = np.array(m.center)
    m.points = (m.points - c)[:, [2, 0, 1]]
    return m


def face(name, size):
    """The parts of a traffic sign, centered at the origin and facing +x, recognized from its name in the map
    (yield, warning, priority road, speed limit, no entry, stop, mandatory direction, parking, bus, or a blue sign
    with an arrow); size is its width [m]."""
    h = size / 2
    square, disc = box(-h, -h, h, h), Point(0, 0).buffer(h)
    arrow = Polygon([(-.05, -.2), (.05, -.2), (.05, .04), (.15, .04), (0, .22), (-.15, .04), (-.05, .04)])
    W, B, R, K = colors.SIGN_WHITE, colors.SIGN_BLUE, colors.SIGN_RED, colors.POST

    def label(s, height, color):
        m = text(s, height)
        m.points[:, 0] += .05
        return colored(m, color)

    n = name.lower()
    back = lambda g: plate(g, -.02, .002, K)
    if "yield" in n or "warning" in n:
        s = 1 if "yield" not in n else -1
        tri = Polygon([(-h, -s * .5 * h), (h, -s * .5 * h), (0, s * 1.2 * h)])
        return [back(tri), plate(tri, .0, .021, R), plate(tri.buffer(-.075, join_style="mitre"), .02, .041, W)]
    if "highway" in n:                                # priority road: a yellow diamond
        d = Polygon([(-h, 0), (0, -h), (h, 0), (0, h)])
        return [back(d), plate(d, .0, .021, W), plate(d.buffer(-.07, join_style="mitre"), .02, .041, colors.SIGN_YELLOW)]
    if "maximum_speed" in n:
        v = "".join(c for c in n.split("speed_")[1] if c.isdigit())
        return [back(disc), plate(disc, .0, .021, R), plate(disc.buffer(-.065), .02, .041, W), label(v, .24, "#1b1b1f")]
    if "no_" in n or "stop" in n:
        return [back(disc), plate(disc, .0, .021, R), plate(box(-.2, -.045, .2, .045), .02, .041, W)]
    if "orders" in n:
        return [back(disc), plate(disc, .0, .021, B), plate(arrow, .02, .041, W)]
    out = [back(square), plate(square, .0, .021, W), plate(square.buffer(-.02, join_style="mitre"), .02, .041, B)]
    if "parking" in n and "forward" not in n:
        return out + [label("P", .36, W)]
    if n.endswith("_bus") and "forward" not in n:
        return out + [label("BUS", .17, W)]
    return out + [plate(arrow, .04, .061, W)]


def lights(n, height):
    """A traffic light with n lamps (2 or 3), facing +x, centered at the origin. No lamp is lit, because the data
    does not say which light was showing."""
    w = height / n * .9
    out = [colored(pv.Box((-.12, .10, -w / 2, w / 2, -height / 2, height / 2)), colors.SIGNAL_BOX)]
    shades = (colors.SIGNAL_RED, colors.SIGNAL_AMBER, colors.SIGNAL_GREEN) if n == 3 else (colors.SIGNAL_RED, colors.SIGNAL_GREEN)
    for i, c in enumerate(shades):
        z = height / 2 - (i + .5) * height / n
        out.append(plate(Point(0, z).buffer(.36 * w), .10, .13, c))
    return out


def read_map():
    """Every sign, traffic light and post in the OpenDRIVE map as (name, x, y [map m], height above the ground of its
    bottom [m], its own height [m], the direction its front faces [rad])."""
    out = []
    for road in ET.parse(XODR_PATH).getroot().findall("road"):
        ss, xy, h = reference_line(road)
        h = np.unwrap(h)
        for o in road.findall("signals/signal") + road.findall("objects/object"):
            name = o.get("name") or ""
            if not ("signs_" in name.lower() or name.startswith(("Signal_", "ZZ_SC_post"))):
                continue
            s, t, a = float(o.get("s")), float(o.get("t")), float(np.interp(float(o.get("s")), ss, h))
            p = np.array([[np.interp(s, ss, xy[:, 0]) - t * math.sin(a), np.interp(s, ss, xy[:, 1]) + t * math.cos(a)]])
            q = to_local(np.vstack([p, p + [[math.cos(a), math.sin(a)]]]))
            a = math.atan2(*(q[1] - q[0])[::-1])
            # the map's heading points along the traffic a sign is for, so the sign's front faces the other way
            yaw = a + float(o.get("hOffset") or o.get("hdg") or 0) + math.pi
            out.append((name, *q[0], float(o.get("zOffset") or 0), float(o.get("height") or .6), yaw))
    return out


# areas where the map's traffic lights are not drawn, (x0, x1, y0, y1) [map m]: the junction of the "intersection"
# scene, where the shuttle yields as at a junction without traffic lights, so drawn lights would only confuse
NO_LIGHTS = ((733., 798., 1646., 1693.),)


def roadside(area):
    """The signs and traffic lights of the map within 15 m of `area`, as props: each post with everything mounted on
    it (signs, lights, mast arms) as one mesh, its foot at the post."""
    items = [i for i in read_map() if Point(i[1], i[2]).distance(area) < 15]
    items = [i for i in items if not (i[0].startswith("Signal_") and
                                      any(x0 <= i[1] <= x1 and y0 <= i[2] <= y1 for x0, x1, y0, y1 in NO_LIGHTS))]
    # first the posts; then every sign and light is mounted on the nearest post
    posts = [i for i in items if "post_" in i[0].lower() and not i[0].startswith(("Signal_3", "Signal_2"))]
    groups = {k: [] for k in range(len(posts))}
    where = np.array([(p[1], p[2]) for p in posts])
    tall = np.array([p[0].startswith("Signal_Post_30") for p in posts])
    for k, (name, x, y, z, h, _) in enumerate(posts):
        big = name.startswith("Signal_Post")
        groups[k].append(tube((0, 0, 0), (0, 0, z + h), .09 if tall[k] else .05 if big else .04, colors.POST))
    for name, x, y, z, h, yaw in items:
        d = np.hypot(*(where - (x, y)).T)
        if name.startswith("Signal_MastArm"):     # a horizontal arm over the road, from a tall post
            length = float(name.split("_")[-1][:-2]) * FT
            k = int(np.argmin(np.where(tall, np.abs(d - length / 2), np.inf)))
            end = 2 * (np.array([x, y]) - where[k])
            groups[k].append(tube((0, 0, 7.55), (*end, 7.55), .06, colors.POST))
            continue
        if "signs_" in name.lower():
            k, parts = int(np.argmin(d)), face(name, .6)
            if d[k] > 1:
                continue
            off = .06
        elif name.startswith(("Signal_3", "Signal_2")):   # a traffic light with 3 or 2 lamps; high ones hang
                                                          # from a mast arm
            n = int(name[7])
            high = z > 5
            k = int(np.argmin(np.where(tall, d, np.inf))) if high else int(np.argmin(d))
            if d[k] > (14 if high else 1.5):
                continue
            parts, off = lights(n, h), .18
        else:
            continue
        for m in parts:
            m = m.translate((off, 0, 0)).rotate_z(np.degrees(yaw))
            groups[k].append(m.translate((x - where[k][0], y - where[k][1], z)))
    return [(pv.merge(g), tuple(where[k])) for k, g in groups.items()]


def read_obj(path):
    """A triangle mesh from an OBJ file, with the color of each triangle (the diffuse color Kd of its material in the
    MTL file the OBJ names) as cell data "rgb". OBJ files are y up; the mesh is turned to z up."""
    folder, colors_of, points, faces, rgb, color = os.path.dirname(path), {}, [], [], [], (128, 128, 128)
    for line in open(path):
        w = line.split()
        if not w:
            continue
        if w[0] == "mtllib":
            name = None
            for m in open(os.path.join(folder, w[1])):
                k = m.split()
                if k and k[0] == "newmtl":
                    name = k[1]
                elif k and k[0] == "Kd":
                    colors_of[name] = tuple(round(255 * float(c)) for c in k[1:4])
        elif w[0] == "v":
            x, y, z = map(float, w[1:4])
            points.append((x, -z, y))
        elif w[0] == "usemtl":
            color = colors_of.get(w[1], color)
        elif w[0] == "f":
            idx = [int(v.split("/")[0]) - 1 for v in w[1:]]
            for a, b in zip(idx[1:-1], idx[2:]):           # polygons as fans of triangles
                faces += [3, idx[0], a, b]
                rgb.append(color)
    m = pv.PolyData(np.array(points), np.array(faces))
    m.cell_data["rgb"] = np.array(rgb, dtype=np.uint8)
    return m


@functools.lru_cache(maxsize=None)
def models():
    """The tree models in TREES, read once."""
    return [read_obj(os.path.join(TREES, f)) for f in sorted(os.listdir(TREES)) if f.endswith(".obj")]


def tree(rng):
    """One of the tree models at random, a little larger or smaller and turned at random."""
    kinds = models()
    m = kinds[rng.integers(len(kinds))].scale(TREE_SIZE * rng.uniform(.88, 1.12)).rotate_z(rng.uniform(0, 360))
    # give every triangle its own corners, so each face keeps one flat color in the low-poly style
    rgb = np.repeat(m.cell_data["rgb"], 3, axis=0)
    flat = pv.PolyData(m.points[m.faces.reshape(-1, 4)[:, 1:].ravel()],
                       np.hstack([[3, 3 * k, 3 * k + 1, 3 * k + 2] for k in range(m.n_cells)]))
    flat["rgb"] = rgb
    return flat


def block_(x0, x1, y0, y1, z0, z1, color):
    """A box from (x0, y0, z0) to (x1, y1, z1)."""
    return colored(pv.Box((x0, x1, y0, y1, z0, z1)), color)


def bench(x=0., y=0., length=1.8):
    """The parts of a bench facing +x, its middle at (x, y), length [m] long; the backrest is at about x - 0.25."""
    h, W, K = length / 2, colors.WOOD, colors.SHELTER
    out = [block_(x - .22 + .16 * i, x - .09 + .16 * i, y - h, y + h, .42, .47, W) for i in range(3)]
    out += [block_(x - .24, x - .20, y - h, y + h, z, z + .12, W) for z in (.58, .75)]      # backrest boards
    for s in (-1, 1):
        c = y + s * (h - .25)
        out += [block_(x - .29, x + .20, c - .03, c + .03, .36, .42, K), block_(x - .29, x - .23, c - .03, c + .03, 0, .42, K),
                block_(x + .14, x + .20, c - .03, c + .03, 0, .42, K), block_(x - .29, x - .24, c - .03, c + .03, .36, .84, K)]
    return out


def shelter():
    """A bus shelter open to +x, about 4.1 m long: (its parts, its glass panes). The parts are the roof, posts and
    frame, a poster case at one end (-y), a bench inside and a bin beside it. The panes are kept apart so they can be
    drawn see-through."""
    L, D, H, K = 2.05, .72, 2.42, colors.SHELTER
    out = [block_(-D - .08, D + .22, -L - .1, L + .1, H, H + .11, K)]
    for y in (-L, -L / 3, L / 3, L):
        out.append(block_(-D - .035, -D + .035, y - .035, y + .035, 0, H, K))
    for y in (-L, L):
        out.append(block_(D - .035, D + .035, y - .035, y + .035, 0, H, K))
    panes = []
    for y0 in (-L, -L / 3, L / 3):
        out += [block_(-D - .02, -D + .02, y0, y0 + 2 * L / 3, z, z + .04, K) for z in (.18, 2.25)]
        panes.append(block_(-D - .012, -D + .012, y0 + .035, y0 + 2 * L / 3 - .035, .22, 2.25, colors.GLASS))
    out.append(block_(-D, D, -L - .09, -L + .09, .15, 2.2, K))
    for s in (-1, 1):
        a, b = sorted((-L + s * .09, -L + s * .105))
        out.append(block_(-D + .12, D - .12, a, b, .35, 2.08, colors.POSTER))
        a, b = sorted((-L + s * .105, -L + s * .115))
        out.append(block_(-D + .24, D - .24, a, b, 1.15, 1.95, colors.SIGN_BLUE))
    out += bench(-.32, .15, 2.4)
    bin_ = pv.Cylinder(center=(D - .25, L + .35, .42), direction=(0, 0, 1), radius=.2, height=.84, resolution=24)
    return out + [colored(bin_, colors.BIN)], panes


def bus_stop():
    """The bus stops of scene.PADS as props (mesh, foot, how far it reaches from its foot [m]): each shelter as two
    props, its parts and its glass (marked with the field "glass", to be drawn see-through), and each bench."""
    out = []
    parts, panes = shelter()
    for x0, y0, x1, y1, what, facing in scene.PADS:
        for group, room in ((parts, 2.4), (panes, 2.4)) if what == "shelter" else ((bench(), 1.0),):
            mesh = pv.merge(group).translate((0, 0, scene.CURB_H)).rotate_z(0 if facing > 0 else 180)
            if group is panes:
                mesh.field_data["glass"] = [1]
            out.append((mesh, ((x0 + x1) / 2, (y0 + y1) / 2), room))
    return out


def trees(grass, seed=7, density=1 / 30):
    """Trees at random places on the `grass` shape, about one per 1/density square meters, at least TREE_SPACING
    apart. They are not in the map. The fixed seed puts them at the same places every time. No trees if the folder
    TREES does not exist."""
    if not os.path.isdir(TREES):
        return []
    rng, inner = np.random.default_rng(seed), grass.buffer(-TREE_MARGIN)
    if inner.is_empty:
        return []
    x0, y0, x1, y1 = inner.bounds
    feet = []
    for _ in range(6000):
        p = rng.uniform((x0, y0), (x1, y1))
        if len(feet) >= inner.area * density:
            break
        if shapely.contains_xy(inner, *p) and all(np.hypot(*(p - q)) > TREE_SPACING for q in feet):
            feet.append(p)
    return [(tree(rng).translate((0, 0, scene.GRASS_H)), tuple(p)) for p in feet]


if __name__ == "__main__":      # lists the signs and posts near the cut_in_087 scene, to check how they are read
    for i in read_map():
        if 845 < i[1] < 872 and 1695 < i[2] < 1800 and "post_60" not in i[0]:
            print(i[0][:45].ljust(46), *(f"{v:7.1f}" for v in i[1:5]), "faces", round(math.degrees(i[5]) % 360))
