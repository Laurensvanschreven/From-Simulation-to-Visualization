"""Draws a frame of a scene at any moment: a block of road with its road users, seen from above at an angle.

View builds everything that does not change once (the map's shapes, the models, the props, the grass) and then
draw(t) places it all for the moment t: the block of road around the subject (or the fixed block), the road users
with their body pitch, shadows and tyre trails, the props along the road, and the marker above the subject.

The camera uses a parallel projection (no perspective), which gives the isometric look. The subject is the first road
user. Props and road users near the edge of the block pop up when they come in and shrink away before they leave,
with a little bounce, so nothing is cut in half by the block's edge."""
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

# The camera and sun angles below are for a subject driving south (-y); for a scene with north=True they turn by 180°.
CAMERA_FROM = {"ahead": -40, "behind": 50}       # the direction the camera looks from, counterclockwise from east [deg]
SUN = np.array([.55, -.35, 1.0])                 # the direction toward the sun
WEST, EAST, AHEAD, BACK = 12.5, 9.5, 25.0, 14.0   # default block around a moving subject: road shown on each side [m]
# for a following view without "reach": half the picture's height, and the height of the picture's center above
# the subject [m]
FRAME = {"behind": (15.0, 2.8), "ahead": (17.4, -2.0)}
ROOM = 1.15                                   # margin around the block when it is fitted into the picture
POP, BOUNCE = .55, 1.9                           # popping in and out takes this long [s]; the overshoot (0: none)

TILT = True                                      # vehicle bodies pitch when braking and accelerating (tilt.py)
MARKER = True                                    # a yellow arrow floating above the subject
MARKER_GAP, MARKER_BOB, MARKER_PERIOD = 1.05, .16, 1.6    # its height above the roof and how far it bobs up and
                                                          # down [m], and the time of one bob [s]
TRAILS = True                                    # dark tyre trails behind the rear wheels, fading out
TRAIL_TIME, TRAIL_ALPHA = 0.8, .75               # how far back in time a trail reaches [s], its opacity at the wheel


def bouncy(x):
    """Eases from 0 (x = 0) to 1 (x = 1), overshooting a little just before the end: the bounce of popping in."""
    return 1 + (BOUNCE + 1) * (x - 1) ** 3 + BOUNCE * (x - 1) ** 2


def arrow(facing):
    """The marker: a thick arrow pointing down with its tip at the origin, its flat side facing the direction
    `facing` [deg, counterclockwise from east], so it can be turned toward the camera."""
    shape = Polygon([(0, 0), (.80, .85), (.34, .85), (.34, 1.75), (-.34, 1.75), (-.34, .85), (-.80, .85)])
    shape = shape.buffer(-.07).buffer(.07, quad_segs=8)
    m = scene.prism(shape, -.16, .16)
    back = scene.prism(shape, -.16, -.16)
    m = m.merge(back)
    m.points = m.points[:, [2, 0, 1]]
    return m.rotate_z(facing)


def users_of(c):
    """The road users of a scene dict (see scenes.py): from a JRC recording ("run") or from CSV files ("users")."""
    if "run" in c:
        return road_users.jrc(c["run"])
    return [road_users.read_csv(**u) for u in c["users"]]


def join(shapes):
    """All shadow shapes joined into one. In rare poses a shadow comes out invalid; then all are repaired first."""
    from shapely import make_valid
    from shapely.errors import GEOSException
    try:
        return scene.unary_union(shapes)
    except GEOSException:
        return scene.unary_union([make_valid(s).buffer(0) for s in shapes])


class View:
    """One scene, ready to draw frames: View("cut_in").draw(20.0) returns the image at 20 s as an RGB array."""

    def __init__(self, name, view=None, size=(1920, 1080), users=None):
        """name: the name of a scene in scenes.py, or a scene dict; view: "behind", "ahead" or "fixed" instead of the
        scene's own view; size: the picture in pixels; users: road users to show instead of the scene's own."""
        c = self.scene = SCENES[name] if isinstance(name, str) else name
        view = view or c["view"]
        self.users = users or users_of(c)
        self.tracks = [u.track for u in self.users]   # a track may be replaced after this, e.g. by a simulated one
        self.pop_subject = False                 # True: the subject too pops in and out at the block's edge
        ego = self.tracks[0]
        self.fixed = view == "fixed"             # True: a still block of the map; False: it moves with the subject
        self.flip = 180 if c.get("north") else 0
        left, right, ahead, back = c.get("reach", (EAST, WEST, AHEAD, BACK))
        # the reach as compass sides: (west, east, south, north) of the subject
        self.reach = (left, right, back, ahead) if self.flip else (right, left, ahead, back)
        # the map is prepared for the whole area the scene can show: the subject's path plus 40 m, or the fixed block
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
        # the sun turns with the camera, so it always shines from the same side in the picture
        turn = np.radians(c["camera"] - CAMERA_FROM["behind"] if self.fixed else self.flip)
        self.sun = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]]) @ SUN
        for direction, power in ((self.sun, .875), (self.eye, .30)):       # the sun, and a fill light from the camera
            light = pv.Light(light_type="scene light", intensity=power)
            light.position, light.focal_point = direction, (0, 0, 0)
            light.positional = False
            pl.add_light(light)
        self.fill = light
        self.actors, self.light, self.bodies, self.pitches, self.parts = [], [], [], {}, []
        # each road user's meshes are added to the plotter once; every frame only their transforms change
        for u in self.users:
            body, wheels = (u.model.body, u.model.wheels) if TILT else ([], u.model.parts)
            bodies = [self.add(m, c, .12) for m, c in body]
            self.bodies.append(bodies)
            self.actors.append(bodies + [self.add(m, c, .12) for m, c in wheels])
            self.parts.append(body + wheels)
            self.light.append(scene.light_meshes(u.model.shade or u.model.parts))
        # props along the road: the map's signs and traffic lights, trees on the grass, the bus stops; each with its
        # foot (x, y), its shadow, and the room it needs to pop in and out
        self.props = []
        near = [(m, f, .3) for m, f in props.roadside(box(lo[0], lo[1], hi[0], hi[1])) + props.trees(self.site["grass"])]
        for mesh, foot, room in near + props.bus_stop():
            dark = Polygon() if "glass" in mesh.field_data else scene.shadow([mesh], (0, 0, 0), self.sun)
            self.props.append((mesh, foot, dark, room))
        near = box(path[:, 0].min() - 21, lo[1], path[:, 0].max() + 21, hi[1])     # grass only where it can be seen
        dark = [moved(d, *foot) for _, foot, d, _ in self.props]
        self.grass = grass.Grass(self.site["grass"].intersection(near), dark)
        self.arrow = arrow(0)
        self.moving = []                         # what is drawn anew every frame, removed before the next
        pl.enable_parallel_projection()
        pl.enable_depth_peeling(12)
        pl.enable_anti_aliasing("ssaa")

    def fit(self):
        """The zoom (half the picture's height [m]) and the height of the picture's center that fit the whole block
        into the picture, with the subject (or the fixed block) in the middle."""
        x0, x1, y0, y1 = self.bounds(0.)
        cx, cy = ((x0 + x1) / 2, (y0 + y1) / 2) if self.fixed else (x0 + self.reach[0], y0 + self.reach[2])
        p = np.array([(x - cx, y - cy, z) for x in (x0, x1) for y in (y0, y1) for z in (scene.BASE, 2.5)])
        a = np.radians(self.az)
        right = np.array([-np.sin(a), np.cos(a), 0])
        up = np.cross(self.eye / np.linalg.norm(self.eye), right)
        h, v = p @ right, p @ up
        return max(np.abs(h).max() * 9 / 16, (v.max() - v.min()) / 2) * ROOM, (v.max() + v.min()) / 2 / up[2]

    def look(self, az):
        """Places the camera on the side az [deg, counterclockwise from east], 33° above the horizon."""
        self.az, a, el = az, np.radians(az), np.radians(33)
        self.eye = 120 * np.array([np.cos(a) * np.cos(el), np.sin(a) * np.cos(el), np.sin(el)])

    def trail(self, k, t, b, strength):
        """The tyre trails of road user k at time t: two ribbons on the road behind its rear wheels, where they were
        during the last TRAIL_TIME seconds, fading out with age and near the block's edge b. strength: 0 to 1."""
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
        """Adds a mesh to the plotter in one color, or in its own "rgb" colors if color is None; returns the actor."""
        kw = dict(scalars="rgb", rgb=True, smooth_shading=True) if color is None else dict(color=color)
        return self.pl.add_mesh(mesh, ambient=.30, diffuse=.78, specular=specular, specular_power=20,
                                render=False, reset_camera=False, **kw)

    def pose(self, k, t):
        """Road user k at time t, interpolated from its track: (x, y [map m], yaw [deg], speed [km/h])."""
        tr = self.tracks[k]
        yaw = np.unwrap(tr.yaw)
        if self.users[k].model.turn_still:       # keep the heading of the last move while standing still
            go = tr.speed > .5
            yaw = np.interp(tr.t, tr.t[go], yaw[go])
        x, y, yaw, v = (float(np.interp(t, tr.t, c)) for c in (tr.x, tr.y, yaw, tr.speed))
        return x, y, np.degrees(yaw), v * 3.6

    def pitch(self, k, t):
        """The body pitch of road user k at time t [deg]; computed once per track, so a replaced track gets its own."""
        tr = self.tracks[k]
        if id(tr) not in self.pitches:
            self.pitches[id(tr)] = tilt.Pitch(tr)
        return self.pitches[id(tr)].at(t)

    def bounds(self, t):
        """The visible block of the map (x0, x1, y0, y1) [m] at time t; t may also be an array of times."""
        if self.fixed:
            return self.scene["block"]
        tr, (w, e, s, n) = self.tracks[0], self.reach
        x, y = np.interp(t, tr.t, tr.x), np.interp(t, tr.t, tr.y)
        return x - w, x + e, y - s, y + n

    def size(self, where, room, t):
        """The scale (0 to about 1.1) at which a prop or road user is drawn at time t: 1 well inside the block, 0
        outside it. When it comes onto the block it grows from 0 with a little bounce, over POP seconds, and before it
        leaves it shrinks away the same way, so nothing is ever cut by the block's edge.
        where: its fixed place (x, y), or its track; room: how far it reaches from that point [m]."""
        dt = np.linspace(0, POP, 34)
        out = 1.
        for way in (-1, 1):                      # look back for when it came in, and ahead for when it leaves
            at = t + way * dt
            x, y = where if isinstance(where, tuple) else (np.interp(at, where.t, where.x), np.interp(at, where.t, where.y))
            x0, x1, y0, y1 = self.bounds(at)
            edge = np.min(np.broadcast_arrays(x - x0, x1 - x, y - y0, y1 - y, dt)[:4], 0) - room
            off = np.flatnonzero(edge <= 0)
            if len(off):
                i = off[0]
                if i == 0:
                    return 0.
                when = dt[i - 1] + (dt[i] - dt[i - 1]) * edge[i - 1] / (edge[i - 1] - edge[i])   # [s] since/until
                out *= bouncy(when / POP)
        return min(out, 1.12)

    def draw(self, t):
        """The frame at time t [s of the tracks] as an RGB array (height x width x 3).

        Everything is moved so that the subject (or the middle of the fixed block) is at the origin, and the camera
        always looks at the origin; this keeps the numbers small, which the renderer needs for precise depth."""
        for a in self.moving:                    # remove what was drawn for the last frame
            self.pl.remove_actor(a, render=False)
        self.moving = []
        cx, cy = self.pose(0, t)[:2]
        b = self.bounds(t)
        if self.fixed:
            cx, cy = (b[0] + b[1]) / 2, (b[2] + b[3]) / 2
        shift = (-cx, -cy, 0)
        for mesh, color in scene.block(self.site, *b):              # the block of road
            self.moving.append(self.add(mesh.translate(shift), color))
        area = box(b[0], b[2], b[1], b[3])
        road = self.site["road"].intersection(area)
        sizes = [self.size(foot, room, t) for _, foot, _, room in self.props]          # how far each prop has popped in
        shown = [self.size(tr, u.model.room, t) if k or self.pop_subject else 1.
                 for k, (u, tr) in enumerate(zip(self.users, self.tracks))]
        blades = self.grass.mesh(b, (cx, cy), 0 if self.fixed else .8, sizes)       # grass grows in at a moving edge
        if blades is not None:
            self.moving.append(self.pl.add_mesh(blades, scalars="rgb", rgb=True, lighting=False,
                                                render=False, reset_camera=False))
        shade = []                               # all shadows of this frame, drawn together at the end
        for (mesh, (x, y), dark, _), g in zip(self.props, sizes):
            if g <= .01:
                continue
            m = mesh.scale(g).translate((x - cx, y - cy, 0))
            self.moving.append(self.pl.add_mesh(m, scalars="rgb", rgb=True, ambient=.45, diffuse=.72,
                                                opacity=.35 if "glass" in mesh.field_data else 1.,
                                                render=False, reset_camera=False))
            shade.append(moved(scaled(dark, g, g, origin=(0, 0)), x, y))
        shade = [join(shade)] if shade else []
        # the road users: move each one's meshes into place, with the body pitched on top of that
        for k, u in enumerate(self.users):
            x, y, yaw, v = self.pose(k, t)
            for a in self.actors[k]:
                a.visibility = bool(shown[k] > .01)
            if shown[k] <= .01:
                continue
            light = self.light[k]
            if u.model.pose:                     # a model that changes shape: built anew for this moment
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
        # all shadows as one shape, so overlapping shadows do not get darker
        for layer in scene.shadow_parts(join(shade), road, area):
            self.moving.append(self.pl.add_mesh(layer.translate(shift), color=colors.SHADOW, opacity=.18,
                                                lighting=False, render=False, reset_camera=False))
        for k, u in enumerate(self.users) if TRAILS else ():
            if shown[k] <= .01 or u.model.rear is None:
                continue
            self.moving.append(self.pl.add_mesh(self.trail(k, t, b, min(shown[k], 1)).translate(shift), scalars="rgba", rgb=True,
                                                lighting=False, render=False, reset_camera=False))
        if MARKER:                               # the marker above the subject, bobbing, turned toward the camera
            x, y, _, _ = self.pose(0, t)
            z = self.users[0].model.roof + MARKER_GAP + MARKER_BOB * np.sin(2 * np.pi * t / MARKER_PERIOD)
            self.mark = self.pl.add_mesh(self.arrow.rotate_z(self.az).translate((x - cx, y - cy, z)), color=colors.MARKER,
                                         ambient=.72, diffuse=.35, render=False, reset_camera=False)
            self.moving.append(self.mark)
        self.pl.camera_position = [self.eye + (0, 0, self.lift), (0, 0, self.lift), (0, 0, 1)]
        self.pl.camera.parallel_scale = self.scale
        self.pl.camera.clipping_range = (20, 250)       # the camera stands 120 m away; this range holds the scene
        self.pl.render()
        return self.pl.screenshot(None, return_img=True)
