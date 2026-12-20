"""The road around a recorded run as a 3D block, from the OpenDRIVE/GeoJSON map.
Only reads from av-shuttle-smartcity."""
import os
import sys

sys.dont_write_bytecode = True
# the shuttle code (its map reading): SHUTTLE_REPO, or its folder next to this one
REPO = os.environ.get("SHUTTLE_REPO") or next(
    (p for p in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", n) for n in (
        "From-Proving-Ground-to-Simulation-A-Two-Dimensional-Behavior-Model-of-an-Automated-Shuttle",
        "av-shuttle-smartcity")) if os.path.isdir(p)), "")
sys.path.insert(0, os.path.abspath(REPO))

import functools

import colors
import ground
import numpy as np
import pyvista as pv
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import substring, unary_union

import stencils
from figures.draw.opendrive_marks import marks
from figures.draw.road_surface import road_surface_curbed
from shuttle_sim.world.map import load_map

CURB_H = 0.152                   # height of curbs and walkways in the OpenDRIVE map
GRASS_H = 0.12                   # chosen: just below the curb
BASE = -0.9                      # underside of the block
LINE_W = 0.15                    # line width in the OpenDRIVE map
DASH, GAP = 3.0, 3.0             # chosen: the map gives no dash pattern


def polygons(g):
    if g.geom_type == "Polygon":
        return [g] if g.area > 1e-4 else []
    return [q for p in getattr(g, "geoms", []) for q in polygons(p)]


def prism(geom, z0, z1):
    """A flat shape as a solid from z0 to z1 (top and walls)."""
    pts, faces, n = [], [], 0
    for p in polygons(geom):
        for tri in shapely.constrained_delaunay_triangles(p).geoms:
            c = np.asarray(shapely.geometry.polygon.orient(tri).exterior.coords)[:3, :2]
            pts.append(np.column_stack([c, np.full(3, z1)]))
            faces.append([3, n, n + 1, n + 2])
            n += 3
        if z1 - z0 > 0.02:
            for r in [p.exterior, *p.interiors]:
                c = np.asarray(r.coords)[:, :2]
                for a, b in zip(c[:-1], c[1:]):
                    pts.append(np.array([[*a, z0], [*b, z0], [*b, z1], [*a, z1]]))
                    faces.append([4, n, n + 1, n + 2, n + 3])
                    n += 4
    if not pts:
        return None
    return pv.PolyData(np.vstack(pts), np.hstack(faces))


def lane_shapes(city_map, *types):
    out = []
    for lane in city_map.lanes_of_type(*types):
        if len(lane.left) > 1 and len(lane.right) > 1:
            out.append(Polygon(np.vstack([lane.left, np.asarray(lane.right)[::-1]])).buffer(0))
    return unary_union(out)


# paved strips behind the walkway for the bus shelter and a bench, next to the map's bus stop sign;
# the shelter itself is not in the map (x0, y0, x1, y1) [map m]
# and what stands there, looking east (1) or west (-1) to the road
PADS = ((845.6, 1703.8, 847.8, 1709.2, "shelter", 1), (846.3, 1711.1, 847.8, 1713.9, "bench", 1),
        (884.7, 1711.1, 886.9, 1716.5, "shelter", -1), (884.7, 1706.4, 886.2, 1709.2, "bench", -1))
JOIN = 0.25                      # solid lines lengthened this much, over the gaps between map pieces


def longer(line, d):
    a, b = line[0] - line[1], line[-1] - line[-2]
    return np.vstack([line[0] + a / np.linalg.norm(a) * d, line, line[-1] + b / np.linalg.norm(b) * d])


def zigzags(found):
    """The bus stop zigzags: the numbers of the marks that form chains of six or more short strokes."""
    k = [i for i, (line, kind) in enumerate(found) if kind == "painted" and len(line) == 2 and 1.5 < LineString(line).length < 4.5]
    ends = np.array([found[i][0] for i in k])
    chain = list(range(len(k)))
    for i in range(len(k)):
        near = np.linalg.norm(ends[i][:, None, None] - ends[None], axis=-1).min((0, 2)) < .3
        new = min(chain[j] for j in np.flatnonzero(near))
        old = {chain[j] for j in np.flatnonzero(near)}
        chain = [new if c in old else c for c in chain]
    return {k[i] for i in range(len(k)) if chain.count(chain[i]) >= 6}


def painted(area):
    """(white, yellow) road markings, yellow the bus stop zigzags; the map's lane lines across junctions are left out, for a calm picture."""
    out, yellow, zigzag = [], [], zigzags(marks())
    inner = unary_union([Polygon(o).buffer(0) for j in load_map().junctions.values()
                         for o in j.outlines if len(o) > 3])
    for i, (line, kind) in enumerate(marks()):
        ls = LineString(line)
        if kind == "curb" or ls.length < .6 or not ls.intersects(area):
            continue
        if i in zigzag:
            yellow.append(ls.buffer(LINE_W / 2, cap_style="square"))
        elif kind == "zebra":
            out.append(Polygon(line))
        elif kind != "painted" and ls.intersection(inner).length > .5 * ls.length:
            continue
        elif kind.endswith("broken") and ls.length > DASH:
            out += [substring(ls, s, min(s + DASH, ls.length)).buffer(LINE_W / 2, cap_style="flat")
                    for s in np.arange(0, ls.length - .5, DASH + GAP)]
        else:
            if kind == "solid":
                line = np.asarray(line)
                line = line[np.r_[True, np.hypot(*np.diff(line, axis=0).T) > 1e-6]]
                if len(line) > 1:
                    ls = LineString(longer(line, JOIN))
            out.append(ls.buffer(LINE_W / 2, cap_style="flat"))
    out.append(stop_lines().intersection(area))
    return unary_union(out), unary_union(yellow)


STOP_W = .50                                     # stop line width [m]; the map gives place and direction only


@functools.lru_cache(maxsize=1)
def stop_lines():
    """The map's stop lines (signals named *StopLine*), across the lane they stand in: from the curb to the
    nearest lane marking, touching both."""
    import math
    import xml.etree.ElementTree as ET
    from figures.draw.opendrive_marks import XODR_PATH, reference_line, to_local
    road = road_surface_curbed(load_map())
    lines = unary_union([LineString(l).buffer(LINE_W / 2) for l, k in marks()       # up to the lane line;
                         if k in ("solid", "broken") and len(l) > 1])                # the road ends at the curb
    out = []
    for rd in ET.parse(XODR_PATH).getroot().findall("road"):
        signals = [g for g in rd.findall("signals/signal") if "StopLine" in g.get("name")]
        if not signals:
            continue
        ss, xy, hdg = reference_line(rd)
        for g in signals:
            s, t = float(g.get("s")), float(g.get("t"))
            a = np.interp(s, ss, np.unwrap(hdg))
            p = np.array([np.interp(s, ss, xy[:, 0]) - t * math.sin(a), np.interp(s, ss, xy[:, 1]) + t * math.cos(a)])
            p, q = to_local(np.array([p, p + [math.cos(a), math.sin(a)]]))
            d = q - p
            d = np.array([-d[1], d[0]]) / np.linalg.norm(d)            # across the road
            cut = LineString([p - 2.6 * d, p + 2.6 * d]).intersection(road).difference(lines)
            parts = [c for c in getattr(cut, "geoms", [cut]) if c.length > .5]
            if parts:
                piece = min(parts, key=lambda c: c.distance(Point(*p)))
                out.append(piece.buffer(STOP_W / 2, cap_style="flat"))
    return unary_union(out)


@functools.lru_cache(maxsize=1)
def site(x0, x1, y0, y1):
    """The flat shapes of a whole site, as {name: shape}."""
    m, area = load_map(), box(x0, y0, x1, y1)
    road = road_surface_curbed(m).intersection(area)
    off = area.difference(road)
    curb = lane_shapes(m, "Curb").intersection(off)
    walk = lane_shapes(m, "Sidewalk").intersection(off).difference(curb)
    walk = walk.buffer(.15, join_style="mitre").buffer(-.15, join_style="mitre")
    walk = walk.intersection(off).difference(curb)
    grass = off.difference(curb).difference(walk)
    wide = grass.buffer(-.3).buffer(.31).intersection(grass)     # thin strips of grass join the walkway
    walk = walk.union(grass.difference(wide))
    pads = unary_union([box(x0 - .6 * (f < 0), y0, x1 + .6 * (f > 0), y1).buffer(-.5).buffer(.5) for x0, y0, x1, y1, _, f in PADS])
    paved = walk.union(pads).buffer(.5).buffer(-.5)                  # rounded corners
    paved = paved.intersection(pads.buffer(.8)).intersection(wide)
    wide, walk = wide.difference(paved), walk.union(paved)
    # a curb on the road side and on the grass side, tiles in between
    paved = walk.union(curb).buffer(.01)
    def edge(shape):                              # its areas only: a mix with lines has no boundary
        shape = unary_union(list(polygons(shape)))
        return LineString() if shape.is_empty else \
            shape.boundary.intersection(paved.buffer(.03)).intersection(area.buffer(-.01))
    road_side, grass_side = edge(road), edge(wide)
    curbs = [ground.Curb(e, paved, CURB_H + .025) for e in (road_side, grass_side)]
    inner = walk.union(curb).difference(unary_union([c.shape for c in curbs]))
    tiles = ground.Tiles(road_side, inner, prism, CURB_H - ground.GROOVE, CURB_H)
    white, yellow = painted(area)
    white = white.union(stencils.painted(area))
    return dict(road=road, curb=curb, walk=walk, grass=wide, curbs=curbs, tiles=tiles,
                grains=[ground.Specks(road, 7), ground.Specks(road, 8)],
                paint=white.intersection(road), zigzag=yellow.intersection(road))


def block(shapes, x0, x1, y0, y1):
    """[(mesh, color)] of the block cut out of a site."""
    area = box(x0, y0, x1, y1)
    cut = {k: g.intersection(area) for k, g in shapes.items() if k not in ("grains", "curbs", "tiles")}
    for k in ("paint", "zigzag"):
        cut[k] = cut[k].intersection(area.buffer(-.15, join_style="mitre"))
    parts = [(prism(area, BASE, -0.25), colors.BLOCK_SIDE), (prism(cut["road"], -0.25, 0.0), colors.ROAD),
             (prism(cut["grass"], -0.25, GRASS_H), colors.GRASS),
             (prism(cut["walk"].union(cut["curb"]), -0.25, CURB_H - ground.GROOVE), colors.CEMENT),
             (prism(cut["paint"], 0.0, 0.012), colors.LINES), (prism(cut["zigzag"], 0.0, 0.014), colors.ZIGZAG)]
    parts += list(zip(shapes["tiles"].mesh(x0, x1, y0, y1), colors.TILES))
    parts += [(c.mesh(x0, x1, y0, y1), colors.CURB) for c in shapes["curbs"]]
    parts += [(g.mesh(x0, x1, y0, y1, .005), c) for g, c in zip(shapes["grains"], colors.ROAD_SPECKS)]
    return [(a, c) for a, c in parts if a is not None]


def light_meshes(parts):
    """The vehicle with few triangles, enough for its shadow."""
    out = []
    for mesh, _ in parts:
        m = mesh.triangulate()
        out.append(m.decimate(1 - 4000 / m.n_cells) if m.n_cells > 4000 else m)
    return out


def shadow(meshes, at, sun):
    """The ground shadow of light_meshes at pose (x, y, yaw [deg]), `sun` the direction to the sun."""
    tris, a = [], np.radians(at[2])
    turn = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    for m in meshes:
        q = m.points[:, :2] @ turn + at[:2] - m.points[:, 2:] * np.asarray(sun[:2]) / sun[2]
        tris.append(shapely.polygons(q[m.faces.reshape(-1, 4)[:, 1:]]))
    tris = np.concatenate(tris)
    tris = tris[shapely.area(tris) > 1e-7]
    for grid in (1e-3, 2e-3, 5e-3):              # a coarser grid when the union fails for a rare pose
        try:
            return shapely.union_all(tris, grid_size=grid).buffer(.01)
        except shapely.errors.GEOSException:
            pass
    return shapely.union_all(shapely.make_valid(tris)).buffer(.01)


def shadow_parts(shape, road, area):
    """Soft-edged: a few see-through layers, on the road and on the raised ground beside it."""
    out = []
    for i, grow in enumerate((.10, .05, 0., -.05)):
        s = shape.buffer(grow).intersection(area)
        for g, z in ((s.intersection(road), .016), (s.difference(road), CURB_H + .028)):
            m = flat(g, z + .002 * i)
            if m is not None:
                out.append(m)
    return out


def flat(geom, z):
    return prism(geom, z, z)
