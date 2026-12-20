"""Symbols painted on the road: lane arrows, the words BUS and STOP, bicycles and yield triangles.

The OpenDRIVE map gives each symbol as an object with a name, a place, a direction and the size of its box, but not
its shape. The shapes are drawn here as flat shapely polygons and stretched into the map's boxes."""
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
    """The shape stretched to w x h meters, centered at the origin."""
    x0, y0, x1, y1 = shape.bounds
    return scale(translate(shape, -(x0 + x1) / 2, -(y0 + y1) / 2), w / (x1 - x0), h / (y1 - y0), origin=(0, 0))


def arrow(forward, side):
    """A lane arrow as the driver sees it, pointing to +y. forward: with a straight-on arrow; side: a turn arrow to
    the left (-1), the right (1) or none (0). In meters, before it is stretched into the map's box."""
    parts = []
    if forward:
        parts += [Polygon([(-.07, 0), (.07, 0), (.07, 1.75), (-.07, 1.75)]), Polygon([(-.27, 1.7), (.27, 1.7), (0, 2.69)])]
    if side:
        low = .55 if forward else 1.25
        parts += [LineString([(0, 0), (0, low), (side * .62, low + .55)]).buffer(.07, cap_style="flat", join_style="mitre"),
                  Polygon([(side * .50, low + .98), (side * .74, low + .08), (side * 1.12, low + .92)])]
    return unary_union(parts)


def word(s):
    """The text s as a polygon, in a bold font, 1 unit high."""
    out = Polygon()
    for ring in TextPath((0, 0), s, size=1, prop=FontProperties(family="DejaVu Sans", weight="bold")).to_polygons():
        out = out.symmetric_difference(Polygon(ring).buffer(0))          # keeps the holes in letters such as O and B
    return out


def bicycle():
    """A bicycle symbol: wheels, frame, saddle and handlebar; about 1.8 wide and 1.06 high."""
    rear, front, pedals, seat, head = (-.54, .36), (.54, .36), (-.08, .34), (-.24, .80), (.36, .80)
    wheels = [Point(p).buffer(.36).difference(Point(p).buffer(.285)) for p in (rear, front)]
    lines = [[rear, pedals, head, seat, rear], [pedals, seat, (-.29, .95)], [front, (.32, .98), (.50, 1.02)]]
    saddle = LineString([(-.42, .98), (-.16, .98)]).buffer(.045)
    return unary_union(wheels + [LineString(p).buffer(.036, join_style="round") for p in lines] + [saddle])


BICYCLES = False                                 # draw the bicycle symbols of the map (off: they are hard to read)
BICYCLE_STRETCH = 1.5                            # how much a bicycle is stretched along the road; the map's box would
                                                 # stretch it about 3 times, too long to recognize


# the symbols, by their name in the map (without "Stencil_"): (shape, True if the top of the symbol points along the
# object's heading in the map, False if it points to the heading's right)
KINDS = {"Arrow_forward": (arrow(1, 0), False), "Arrow_left": (arrow(0, -1), False), "Arrow_right": (arrow(0, 1), False),
         "Arrow_Forward_left": (arrow(1, -1), False), "Arrow_Forward_right": (arrow(1, 1), False),
         "BUS": (word("BUS"), True), "Stop": (word("STOP"), True), "Bycicle_way_02": (bicycle(), False),
         "Yield": (Polygon([(-1, 1), (1, 1), (0, -1)]).difference(Polygon([(-.62, .80), (.62, .80), (0, -.50)])), False)}


def painted(area):
    """All symbols of the map within `area` (a shapely shape, map coordinates), as one shape."""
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
            # OpenDRIVE places objects along a road's reference line: s along it, t to the left of it
            s, t = float(o.get("s")), float(o.get("t"))
            a = float(np.interp(s, ss, h))
            p = np.array([[np.interp(s, ss, xy[:, 0]) - t * math.sin(a), np.interp(s, ss, xy[:, 1]) + t * math.cos(a)]])
            q = to_local(np.vstack([p, p + [[math.cos(a), math.sin(a)]]]))     # the place and heading in map coordinates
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
