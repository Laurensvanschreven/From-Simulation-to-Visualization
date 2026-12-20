"""Saves a scene at one moment for rendering in Blender (blender/render.py).

    ./run.sh blender/export.py <scene> <time> out.npz

The scene is built and drawn exactly as for a normal frame; then every visible mesh is saved with its corners
(already moved into place), triangles, colors and a kind (body, part, ground, grass, glass, trail, mark or prop) that
tells render.py which material to give it. The camera and the sun are saved too."""
import os
import sys
sys.path.insert(0, os.getcwd())
import numpy as np
import pyvista as pv

import colors
import scene
import view

name, t, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
scene.shadow_parts = lambda *a: []                        # no drawn shadows: Blender casts real ones
v = view.View(name)
blades, make = [], v.grass.mesh


def remember(*args):
    """Keeps the grass mesh drawn for this frame, to recognize it among the meshes below."""
    blades.append(make(*args))
    return blades[-1]


v.grass.mesh = remember
v.draw(t)

data, n = {}, 0


def put(mesh, color, kind, matrix=None):
    """Adds one object to the file: corners (moved by `matrix`, a 4x4 transform, if given), triangles, a color per
    corner (0 to 1, from the mesh's own colors or else from `color`), opacity per corner, and its kind."""
    global n
    m = mesh if isinstance(mesh, pv.PolyData) else mesh.extract_surface(algorithm=None)
    m = m.triangulate()
    p = np.asarray(m.points, float)
    if matrix is not None:
        p = p @ matrix[:3, :3].T + matrix[:3, 3]
    see = m.point_data["rgba"][:, 3] / 255 if "rgba" in m.point_data else np.ones(len(p))
    c = m.point_data["rgba"] if "rgba" in m.point_data else m.point_data["rgb"] if "rgb" in m.point_data else np.tile([int(color[i:i + 2], 16) for i in (1, 3, 5)], (len(p), 1))
    data.update({f"p{n}": p.astype(np.float32), f"f{n}": m.faces.reshape(-1, 4)[:, 1:].astype(np.int32),
                 f"c{n}": (np.asarray(c)[:, :3] / 255).astype(np.float32), f"k{n}": kind, f"a{n}": see.astype(np.float32)})
    n += 1


# the road users: their parts with the transform that places them in this frame
for k, parts in enumerate(v.parts):
    for j, (mesh, color) in enumerate(parts):
        if not v.actors[k][j].visibility:
            continue
        put(mesh, color, "body" if j == 0 else "part", np.asarray(v.actors[k][j].user_matrix))
# everything else drawn this frame: road block, grass, props, trails, shadows, the marker
for a in v.moving:
    mesh = a.mapper.dataset
    if "rgba" in mesh.point_data:
        put(mesh, None, "trail")
        continue
    rgb = "rgb" in mesh.point_data
    put(mesh, None if rgb else a.prop.color.hex_rgb, "mark" if a is getattr(v, "mark", None) else "ground" if not rgb else "grass" if mesh is blades[-1] else "glass" if "glass" in mesh.field_data else "body" if "smooth" in mesh.field_data else "prop")
data.update(n=n, eye=v.eye, lift=v.lift, scale=v.scale, sun=v.sun)
np.savez(out, **data)
print(out, n, "objects")
