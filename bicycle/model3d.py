"""Right half: the 3D shuttle driving the same drive, its four wheels steered the way they roll, the turning center
and its lines on the ground."""
import numpy as np
import pyvista as pv
from shapely.geometry import LineString, MultiLineString, Point, box

import colors
import scene
import vehicles
from bike import E, GHOST, L, PATH, TURN, geometry, heading, real_wheels, wheel_angle
from diagram import FOLLOW, GRID

PANEL = (960, 1080)
HALF = 7.4                                   # half the picture's height [m]
AZ, EL = -112., 36.                          # the camera: from south-south-west, this high [deg]
SUN = np.array([.45, -.55, 1.0])
GROUND, GRID_COLOR = "#f3f4f6", "#dcdfe4"
WHEEL_R = .31                                # the 3D shuttle's wheels (vehicles.shuttle)
WHEEL_PARTS = 8                              # tyre, rim, hub, five spokes


def matrix(rot_z=0., at=(0, 0, 0), spin_y=0., about=(0, 0, 0)):
    """Turn by spin_y about the y axis and rot_z about the z axis, both through `about`, then move to `at`."""
    cy, sy, cz, sz = np.cos(spin_y), np.sin(spin_y), np.cos(rot_z), np.sin(rot_z)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = Rz @ Ry
    m[:3, 3] = np.asarray(at) + np.asarray(about) - m[:3, :3] @ np.asarray(about)
    return m


class Stage:
    def __init__(self, motion):
        self.motion = motion
        pl = self.pl = pv.Plotter(off_screen=True, window_size=PANEL, lighting="none")
        pl.set_background("white")
        a, e = np.radians(AZ), np.radians(EL)
        self.eye = 120 * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
        for direction, power in ((SUN, .85), (self.eye, .32)):
            light = pv.Light(light_type="scene light", intensity=power)
            light.position, light.focal_point = direction, (0, 0, 0)
            light.positional = False
            pl.add_light(light)
        lo, hi = motion.p.min(0) - 40, motion.p.max(0) + 40
        pl.add_mesh(scene.flat(box(lo[0], lo[1], hi[0], hi[1]), -.01), color=GROUND, ambient=.55, diffuse=.5)
        lines = [LineString([(x, lo[1]), (x, hi[1])]) for x in np.arange(np.floor(lo[0] / GRID) * GRID, hi[0], GRID)]
        lines += [LineString([(lo[0], y), (hi[0], y)]) for y in np.arange(np.floor(lo[1] / GRID) * GRID, hi[1], GRID)]
        pl.add_mesh(scene.flat(MultiLineString(lines).buffer(.025, cap_style="flat"), 0.), color=GRID_COLOR,
                    lighting=False)
        parts = vehicles.shuttle()
        body, wheels = parts[:-4 * WHEEL_PARTS], parts[-4 * WHEEL_PARTS:]
        self.light_parts = scene.light_meshes(parts)
        self.body = [self.add(m, c) for m, c in body]
        # vehicles.wheels: rear axle first, right wheel first; one wheel is WHEEL_PARTS parts in a row
        self.wheels = []
        for k, (ax, side) in enumerate(((-1.4, -1), (-1.4, 1), (1.4, -1), (1.4, 1))):
            group = wheels[k * WHEEL_PARTS:(k + 1) * WHEEL_PARTS]
            center = np.mean([m.center for m, _ in group[:1]], axis=0)
            self.wheels.append((center, [self.add(m, c) for m, c in group]))
        self.moving = []
        pl.enable_parallel_projection()
        pl.enable_anti_aliasing("ssaa")

    def add(self, mesh, color):
        kw = dict(scalars="rgb", rgb=True, smooth_shading=True) if color is None else dict(color=color)
        return self.pl.add_mesh(mesh, ambient=.30, diffuse=.78, specular=.12, specular_power=20, render=False,
                                reset_camera=False, **kw)

    def flat(self, shape, z, color, opacity=1.):
        m = scene.flat(shape, z)
        if m is not None:
            self.moving.append(self.pl.add_mesh(m, color=color, opacity=opacity, lighting=False, render=False,
                                                reset_camera=False))

    def picture(self, t):
        for a in self.moving:
            self.pl.remove_actor(a, render=False)
        self.moving = []
        mo = self.motion
        k = mo.index(t)
        I, psi, delta, v, dist = mo.at(t)
        G, F, icr = geometry(I, psi, delta)
        whole = matrix(psi, (*G, 0))
        for a in self.body:
            a.user_matrix = whole
        for (center, actors), p in zip(self.wheels, [real_wheels(I, psi)[j] for j in (3, 2, 1, 0)]):
            steer = wheel_angle(I, psi, delta, p) - psi
            m = whole @ matrix(steer, (0, 0, 0), dist / WHEEL_R, center)
            for a in actors:
                a.user_matrix = m
        shade = scene.shadow(self.light_parts, (*G, np.degrees(psi)), SUN)
        self.flat(shade, .012, colors.SHADOW, .2)
        path = LineString(mo.p[:k + 1:6]) if k >= 12 else None
        if path is not None:
            self.flat(path.buffer(.09), .02, PATH)
        turning = min(1., abs(np.degrees(delta)) / 2.)
        if icr is not None and turning > 0:
            R = abs(L / np.tan(delta))
            reach = min(np.pi, 30. / R)                      # the circle I drives on, 30 m either way of I
            start = np.arctan2(*(I - icr)[::-1])
            arc = icr + R * np.column_stack([np.cos(a := start + np.linspace(-reach, reach, 240)), np.sin(a)])
            self.flat(LineString(arc).buffer(.03), .015, TURN, .35 * turning)
            for p in real_wheels(I, psi):
                self.flat(LineString([p, icr]).buffer(.025), .017, GHOST, .9 * turning)
            for p in (I, F):
                self.flat(LineString([p, icr]).buffer(.05), .025, TURN, turning)
            self.flat(Point(icr).buffer(.28), .03, TURN, turning)
        ts = np.linspace(max(t - FOLLOW, 0), t, 12)
        c = np.mean([mo.at(x)[0] + E * heading(mo.at(x)[1]) for x in ts], axis=0)
        focal = np.array([c[0], c[1], .8])
        self.pl.camera_position = [focal + self.eye, focal, (0, 0, 1)]
        self.pl.camera.parallel_scale = HALF
        self.pl.camera.clipping_range = (20, 250)
        self.pl.render()
        return self.pl.screenshot(None, return_img=True)[..., :3]
