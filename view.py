"""Draws a scene at any moment, isometric: the block of road around its road users (road_users.py).
The first road user is the subject: the camera follows it and the marker stands above it."""
import numpy as np
import pyvista as pv
from shapely.affinity import scale as scaled, translate as moved
from shapely.geometry import Polygon, box

import colors
import grass
import props
import road_users
import scene
import tilt
from scenes import SCENES

# for a shuttle driving south; driving north everything is turned half way around
CAMERA_FROM = {"ahead": -40, "behind": 50}       # compass side of the camera, from east [deg]
SUN = np.array([.55, -.35, 1.0])                 # direction to the sun
WEST, EAST, AHEAD, BACK = 12.5, 9.5, 25.0, 14.0   # the block around the shuttle [m]
# per view: half the picture's height, and how far the picture's center is above the shuttle [m]
FRAME = {"behind": (15.0, 2.8), "ahead": (17.4, -2.0)}
ROOM = 1.15                                   # space around the fitted block
POP, BOUNCE = .55, 1.9                           # props pop up and away in this time [s]; 0: no overshoot, 1.7: 10 %

TILT = True                                      # bodies pitch when braking and accelerating (tilt.py)
MARKER = True                                    # an arrow above the subject
MARKER_GAP, MARKER_BOB, MARKER_PERIOD = 1.05, .16, 1.6    # above the roof, up and down [m], one bob [s]
TRAILS = True                                    # where the rear wheels drove, fading out
TRAIL_TIME, TRAIL_ALPHA = 0.8, .75               # how far back [s], how strong at the wheel


def bouncy(x):
    """From 0 to 1 with a little too much just before the end."""
    return 1 + (BOUNCE + 1) * (x - 1) ** 3 + BOUNCE * (x - 1) ** 2


def arrow(facing):
    """An arrow pointing down, its tip at the origin, its flat side to compass direction `facing` [deg]."""
    shape = Polygon([(0, 0), (.80, .85), (.34, .85), (.34, 1.75), (-.34, 1.75), (-.34, .85), (-.80, .85)])
    shape = shape.buffer(-.07).buffer(.07, quad_segs=8)
    m = scene.prism(shape, -.16, .16)
    back = scene.prism(shape, -.16, -.16)
    m = m.merge(back)
    m.points = m.points[:, [2, 0, 1]]
    return m.rotate_z(facing)


def users_of(c):
    """The road users of a scene (scenes.py): a JRC recording ("run"), or CSV files ("users", see road_users.read_csv)."""
    if "run" in c:
        return road_users.jrc(c["run"])
    return [road_users.read_csv(**u) for u in c["users"]]


def join(shapes):
    """The union of the shadows; a shape that comes out invalid (seldom, in a tight turn) is mended first."""
    from shapely import make_valid
    from shapely.errors import GEOSException
    try:
        return scene.unary_union(shapes)
    except GEOSException:
        return scene.unary_union([make_valid(s).buffer(0) for s in shapes])


class View:
    def __init__(self, name, view=None, size=(1920, 1080), users=None):
        """name: a scene of scenes.py, or such a dict; users: its road users, if not those the scene names."""
        c = self.scene = SCENES[name] if isinstance(name, str) else name
        view = view or c["view"]
        self.users = users or users_of(c)
        self.tracks = [u.track for u in self.users]   # may be swapped after the start, e.g. for a simulated drive
        self.pop_subject = False                 # the subject too pops up and away at the block's edge (grid tiles)
        ego = self.tracks[0]
        self.fixed = view == "fixed"             # a still block of the map; else the block moves with the subject
        self.flip = 180 if c.get("north") else 0
        left, right, ahead, back = c.get("reach", (EAST, WEST, AHEAD, BACK))
        self.reach = (left, right, back, ahead) if self.flip else (right, left, ahead, back)   # west, east, south, north
        shown = (ego.t > c["start"] - 1) & (ego.t < c["end"] + 1)
        path = np.column_stack([ego.x, ego.y])[shown]
        if self.fixed:
            path = np.array(c["block"]).reshape(2, 2).T
        lo, hi = path.min(0) - 40, path.max(0) + 40
        self.site = scene.site(lo[0], hi[0], lo[1], hi[1])

        pl = self.pl = pv.Plotter(off_screen=True, window_size=size, lighting="none")
        pl.set_background(colors.BACKGROUND)
        self.look(c["camera"] if self.fixed else CAMERA_FROM[view] + self.flip)
        self.scale, self.lift = self.fit() if self.fixed or "reach" in c else FRAME[view]
        # the sun stands right of the camera
        turn = np.radians(c["camera"] - CAMERA_FROM["behind"] if self.fixed else self.flip)
        self.sun = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]]) @ SUN
        for direction, power in ((self.sun, .875), (self.eye, .30)):
            light = pv.Light(light_type="scene light", intensity=power)
            light.position, light.focal_point = direction, (0, 0, 0)
            light.positional = False
            pl.add_light(light)
        self.fill = light                        # the last one, from the camera's side
        self.actors, self.light, self.bodies, self.pitches, self.parts = [], [], [], {}, []
        for u in self.users:
            # the body pitches when braking and accelerating, the wheels stay on the road
            body, wheels = (u.model.body, u.model.wheels) if TILT else ([], u.model.parts)
            bodies = [self.add(m, c, .12) for m, c in body]
            self.bodies.append(bodies)
            self.actors.append(bodies + [self.add(m, c, .12) for m, c in wheels])
            self.parts.append(body + wheels)
            self.light.append(scene.light_meshes(u.model.shade or u.model.parts))
        self.props = []
        near = [(m, f, .3) for m, f in props.roadside(box(lo[0], lo[1], hi[0], hi[1])) + props.trees(self.site["grass"])]
        for mesh, foot, room in near + props.bus_stop():
            dark = Polygon() if "glass" in mesh.field_data else scene.shadow([mesh], (0, 0, 0), self.sun)
            self.props.append((mesh, foot, dark, room))
        near = box(path[:, 0].min() - 21, lo[1], path[:, 0].max() + 21, hi[1])
        dark = [moved(d, *foot) for _, foot, d, _ in self.props]
        self.grass = grass.Grass(self.site["grass"].intersection(near), dark)
        self.arrow = arrow(0)
        self.moving = []
        pl.enable_parallel_projection()
        pl.enable_depth_peeling(12)
        pl.enable_anti_aliasing("ssaa")

    def fit(self):
        """(half the picture's height, height of its center) that show the whole block, the shuttle in the middle."""
        x0, x1, y0, y1 = self.bounds(0.)
        cx, cy = ((x0 + x1) / 2, (y0 + y1) / 2) if self.fixed else (x0 + self.reach[0], y0 + self.reach[2])
        p = np.array([(x - cx, y - cy, z) for x in (x0, x1) for y in (y0, y1) for z in (scene.BASE, 2.5)])
        a = np.radians(self.az)
        right = np.array([-np.sin(a), np.cos(a), 0])
        up = np.cross(self.eye / np.linalg.norm(self.eye), right)
        h, v = p @ right, p @ up
        return max(np.abs(h).max() * 9 / 16, (v.max() - v.min()) / 2) * ROOM, (v.max() + v.min()) / 2 / up[2]

    def look(self, az):
        """Put the camera on compass side az [deg]."""
        self.az, a, el = az, np.radians(az), np.radians(33)
        self.eye = 120 * np.array([np.cos(a) * np.cos(el), np.sin(a) * np.cos(el), np.sin(el)])

    def trail(self, k, t, b, strength):
        """Two ribbons on the road behind road user k's rear wheels, see-through toward the past."""
        back, side, width = self.users[k].model.rear
        age = np.linspace(0, TRAIL_TIME, 41)
        p = np.array([self.pose(k, max(t - a, 0))[:3] for a in age])
        c, s = np.cos(np.radians(p[:, 2])), np.sin(np.radians(p[:, 2]))
        color = [int(self.users[k].model.trail[i:i + 2], 16) for i in (1, 3, 5)]
        points, faces, rgba = [], [], []
        for y0 in (-side, side):
            n = len(points) * 2 * len(age)
            q = np.stack([np.column_stack([p[:, 0] + c * back - s * y, p[:, 1] + s * back + c * y, np.full(len(p), .026)])
                          for y in (y0 - width / 2, y0 + width / 2)], 1).reshape(-1, 3)
            edge = np.min([q[:, 0] - b[0], b[1] - q[:, 0], q[:, 1] - b[2], b[3] - q[:, 1]], 0)
            fade = np.repeat((1 - age / TRAIL_TIME) ** 1.3, 2) * np.clip(edge / .8, 0, 1) * TRAIL_ALPHA * strength
            points.append(q)
            rgba.append(np.column_stack([np.tile(color, (len(q), 1)), 255 * fade]))
            faces += [(4, n + 2 * i, n + 2 * i + 1, n + 2 * i + 3, n + 2 * i + 2) for i in range(len(age) - 1)]
        m = pv.PolyData(np.concatenate(points), np.hstack(faces))
        m["rgba"] = np.concatenate(rgba).astype(np.uint8)
        return m

    def add(self, mesh, color, specular=0.):
        kw = dict(scalars="rgb", rgb=True, smooth_shading=True) if color is None else dict(color=color)
        return self.pl.add_mesh(mesh, ambient=.30, diffuse=.78, specular=specular, specular_power=20,
                                render=False, reset_camera=False, **kw)

    def pose(self, k, t):
        """(x, y, yaw [deg], speed [km/h]) of road user k."""
        tr = self.tracks[k]
        yaw = np.unwrap(tr.yaw)
        if self.users[k].model.turn_still:       # standing still, the recorded heading means nothing
            go = tr.speed > .5
            yaw = np.interp(tr.t, tr.t[go], yaw[go])
        x, y, yaw, v = (float(np.interp(t, tr.t, c)) for c in (tr.x, tr.y, yaw, tr.speed))
        return x, y, np.degrees(yaw), v * 3.6

    def pitch(self, k, t):
        """Body pitch of road user k [deg], from its track as it is now (a track may be swapped after the start)."""
        tr = self.tracks[k]
        if id(tr) not in self.pitches:
            self.pitches[id(tr)] = tilt.Pitch(tr)
        return self.pitches[id(tr)].at(t)

    def bounds(self, t):
        """(x0, x1, y0, y1) of the block at time t, or at several times."""
        if self.fixed:
            return self.scene["block"]
        tr, (w, e, s, n) = self.tracks[0], self.reach
        x, y = np.interp(t, tr.t, tr.x), np.interp(t, tr.t, tr.y)
        return x - w, x + e, y - s, y + n

    def size(self, where, room, t):
        """How large something is: it pops up when it comes onto the block and away before it leaves.
        where: its place (x, y), or its track; room: the space it needs around it [m]."""
        dt = np.linspace(0, POP, 34)
        out = 1.
        for way in (-1, 1):                      # time since it came, time until it goes
            at = t + way * dt
            x, y = where if isinstance(where, tuple) else (np.interp(at, where.t, where.x), np.interp(at, where.t, where.y))
            x0, x1, y0, y1 = self.bounds(at)
            edge = np.min(np.broadcast_arrays(x - x0, x1 - x, y - y0, y1 - y, dt)[:4], 0) - room
            off = np.flatnonzero(edge <= 0)
            if len(off):
                i = off[0]
                if i == 0:
                    return 0.
                when = dt[i - 1] + (dt[i] - dt[i - 1]) * edge[i - 1] / (edge[i - 1] - edge[i])
                out *= bouncy(when / POP)
        return min(out, 1.12)

    def draw(self, t):
        """The image at time t. The subject stays at the origin, or the map's block in the fixed view."""
        for a in self.moving:
            self.pl.remove_actor(a, render=False)
        self.moving = []
        cx, cy = self.pose(0, t)[:2]
        b = self.bounds(t)
        if self.fixed:
            cx, cy = (b[0] + b[1]) / 2, (b[2] + b[3]) / 2
        shift = (-cx, -cy, 0)
        for mesh, color in scene.block(self.site, *b):
            self.moving.append(self.add(mesh.translate(shift), color))
        area = box(b[0], b[2], b[1], b[3])
        road = self.site["road"].intersection(area)
        sizes = [self.size(foot, room, t) for _, foot, _, room in self.props]
        shown = [self.size(tr, u.model.room, t) if k or self.pop_subject else 1.
                 for k, (u, tr) in enumerate(zip(self.users, self.tracks))]
        blades = self.grass.mesh(b, (cx, cy), 0 if self.fixed else .8, sizes)
        if blades is not None:
            self.moving.append(self.pl.add_mesh(blades, scalars="rgb", rgb=True, lighting=False,
                                                render=False, reset_camera=False))
        shade = []
        for (mesh, (x, y), dark, _), g in zip(self.props, sizes):
            if g <= .01:
                continue
            m = mesh.scale(g).translate((x - cx, y - cy, 0))
            self.moving.append(self.pl.add_mesh(m, scalars="rgb", rgb=True, ambient=.45, diffuse=.72,
                                                opacity=.35 if "glass" in mesh.field_data else 1.,
                                                render=False, reset_camera=False))
            shade.append(moved(scaled(dark, g, g, origin=(0, 0)), x, y))
        shade = [join(shade)] if shade else []
        for k, u in enumerate(self.users):
            x, y, yaw, v = self.pose(k, t)
            for a in self.actors[k]:
                a.visibility = bool(shown[k] > .01)
            if shown[k] <= .01:
                continue
            light = self.light[k]
            if u.model.pose:                     # a body built anew for this moment
                body = u.model.pose(self.tracks[k], t)
                light = [body]
                self.moving.append(self.add(body.scale(shown[k]).rotate_z(yaw).translate((x - cx, y - cy, 0)), None))
            m = pv.Transform().scale(shown[k]).rotate_z(yaw).translate((x - cx, y - cy, 0)).matrix
            for a in self.actors[k]:
                a.user_matrix = m
            if self.bodies[k]:
                body = m @ tilt.matrix(self.pitch(k, t))
                for a in self.bodies[k]:
                    a.user_matrix = body
            shade.append(scaled(scene.shadow(light, (x, y, yaw), self.sun), shown[k], shown[k], origin=(x, y)))
        for layer in scene.shadow_parts(join(shade), road, area):
            self.moving.append(self.pl.add_mesh(layer.translate(shift), color=colors.SHADOW, opacity=.18,
                                                lighting=False, render=False, reset_camera=False))
        for k, u in enumerate(self.users) if TRAILS else ():
            if shown[k] <= .01 or u.model.rear is None:
                continue
            self.moving.append(self.pl.add_mesh(self.trail(k, t, b, min(shown[k], 1)).translate(shift), scalars="rgba", rgb=True,
                                                lighting=False, render=False, reset_camera=False))
        if MARKER:
            x, y, _, _ = self.pose(0, t)
            z = self.users[0].model.roof + MARKER_GAP + MARKER_BOB * np.sin(2 * np.pi * t / MARKER_PERIOD)
            self.mark = self.pl.add_mesh(self.arrow.rotate_z(self.az).translate((x - cx, y - cy, z)), color=colors.MARKER,
                                         ambient=.72, diffuse=.35, render=False, reset_camera=False)
            self.moving.append(self.mark)
        self.pl.camera_position = [self.eye + (0, 0, self.lift), (0, 0, self.lift), (0, 0, 1)]
        self.pl.camera.parallel_scale = self.scale
        self.pl.camera.clipping_range = (20, 250)
        self.pl.render()
        return self.pl.screenshot(None, return_img=True)
