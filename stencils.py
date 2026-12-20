"""Symbols painted on the road: arrows, BUS, STOP, bicycles, yield triangles.
Place, direction and size are the map's; the shapes are drawn here."""
import math
import xml.etree.ElementTree as ET

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from shapely.affinity import affine_transform, scale, translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from figures.draw.opendrive_marks import XODR_PATH, reference_line, to_local


def fitted(shape, w, h):
    """The shape stretched to w x h, centered at the origin."""
    x0, y0, x1, y1 = shape.bounds
    return scale(translate(shape, -(x0 + x1) / 2, -(y0 + y1) / 2), w / (x1 - x0), h / (y1 - y0), origin=(0, 0))


def arrow(forward, side):
    """Seen by the driver, y ahead; side: -1 left, 1 right, 0 none. Meters, before stretching."""
    parts = []
    if forward:
        parts += [Polygon([(-.07, 0), (.07, 0), (.07, 1.75), (-.07, 1.75)]), Polygon([(-.27, 1.7), (.27, 1.7), (0, 2.69)])]
    if side:
        low = .55 if forward else 1.25
        parts += [LineString([(0, 0), (0, low), (side * .62, low + .55)]).buffer(.07, cap_style="flat", join_style="mitre"),
                  Polygon([(side * .50, low + .98), (side * .74, low + .08), (side * 1.12, low + .92)])]
    return unary_union(parts)


def word(s):
    out = Polygon()
    for ring in TextPath((0, 0), s, size=1, prop=FontProperties(family="DejaVu Sans", weight="bold")).to_polygons():
        out = out.symmetric_difference(Polygon(ring).buffer(0))          # holes inside letters
    return out


def bicycle():
    """Wheels, diamond frame, saddle and handlebar; 1.8 wide, 1.06 high."""
    rear, front, pedals, seat, head = (-.54, .36), (.54, .36), (-.08, .34), (-.24, .80), (.36, .80)
    wheels = [Point(p).buffer(.36).difference(Point(p).buffer(.285)) for p in (rear, front)]
    lines = [[rear, pedals, head, seat, rear], [pedals, seat, (-.29, .95)], [front, (.32, .98), (.50, 1.02)]]
    saddle = LineString([(-.42, .98), (-.16, .98)]).buffer(.045)
    return unary_union(wheels + [LineString(p).buffer(.036, join_style="round") for p in lines] + [saddle])


BICYCLES = False                                 # left out for now
BICYCLE_STRETCH = 1.5                            # along the road; the map's box would make it 3, too long to recognize


# name in the map: (shape, whether the symbol's top points along the object's heading or to its right)
KINDS = {"Arrow_forward": (arrow(1, 0), False), "Arrow_left": (arrow(0, -1), False), "Arrow_right": (arrow(0, 1), False),
         "Arrow_Forward_left": (arrow(1, -1), False), "Arrow_Forward_right": (arrow(1, 1), False),
         "BUS": (word("BUS"), True), "Stop": (word("STOP"), True), "Bycicle_way_02": (bicycle(), False),
         "Yield": (Polygon([(-1, 1), (1, 1), (0, -1)]).difference(Polygon([(-.62, .80), (.62, .80), (0, -.50)])), False)}


def painted(area):
    out = []
    for road in ET.parse(XODR_PATH).getroot().findall("road"):
        ss, xy, h = reference_line(road)
        h = np.unwrap(h)
        for o in road.findall("objects/object"):
            kind = KINDS.get((o.get("name") or "").removeprefix("Stencil_"))
            if not BICYCLES and "Bycicle" in (o.get("name") or ""):
                continue
            if kind is None or not (o.get("name") or "").startswith("Stencil_"):
                continue
            s, t = float(o.get("s")), float(o.get("t"))
            a = float(np.interp(s, ss, h))
            p = np.array([[np.interp(s, ss, xy[:, 0]) - t * math.sin(a), np.interp(s, ss, xy[:, 1]) + t * math.cos(a)]])
            q = to_local(np.vstack([p, p + [[math.cos(a), math.sin(a)]]]))
            a = math.atan2(*(q[1] - q[0])[::-1]) + float(o.get("hdg") or 0)
            along, across = float(o.get("length")), float(o.get("width"))
            shape, ahead = kind
            top = a if ahead else a - math.pi / 2
            g = fitted(shape, across, along) if ahead else fitted(shape, along, across)
            if "Bycicle" in o.get("name"):
                x0, y0, x1, y1 = shape.bounds
                g = fitted(shape, along, along * (y1 - y0) / (x1 - x0) * BICYCLE_STRETCH)
            c, n = math.cos(top), math.sin(top)
            out.append(affine_transform(g, [n, c, -c, n, *q[0]]))
    return unary_union(out).intersection(area)
