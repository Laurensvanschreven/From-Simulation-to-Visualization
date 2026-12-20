"""Saves the models that are made in code as OBJ files with their colors (an MTL file each) in assets/models/.

    ./run.sh assets/make_models.py

The files open in Blender and most other 3D tools, and can be used as a starting point for your own models; a scene
can show any OBJ file for a road user (see road_users.from_obj). The vehicles come from vehicles.py, the bus shelter
and the bench from props.py. Units are meters, y is up (the OBJ convention), and the origin is on the ground."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import pyvista as pv

import props
import vehicles

OUT = os.path.join(HERE, "models")


def triangles(parts):
    """All (mesh, color) parts as one triangle mesh: (corners, triangles, color per triangle as 0-255 RGB).
    A part's color is used for all its triangles; with color None the mesh's own "rgb" colors are used."""
    points, faces, rgb, n = [], [], [], 0
    for mesh, color in parts:
        m = (mesh if isinstance(mesh, pv.PolyData) else mesh.extract_surface(algorithm=None)).triangulate()
        f = m.faces.reshape(-1, 4)[:, 1:]
        if color is not None:
            c = np.tile([int(color[i:i + 2], 16) for i in (1, 3, 5)], (len(f), 1))
        elif "rgb" in m.cell_data:
            c = np.asarray(m.cell_data["rgb"])[:, :3]
        else:
            c = np.asarray(m.point_data["rgb"])[f[:, 0], :3]        # a triangle takes its first corner's color
        points.append(np.asarray(m.points))
        faces.append(f + n)
        rgb.append(c)
        n += m.n_points
    return np.vstack(points), np.vstack(faces), np.vstack(rgb).astype(int)


def write(name, parts):
    """Writes assets/models/<name>.obj and .mtl: one material per color, the triangles grouped by material."""
    p, f, c = triangles(parts)
    keys = [f"c{r:02x}{g:02x}{b:02x}" for r, g, b in c]
    with open(os.path.join(OUT, f"{name}.mtl"), "w") as out:
        for k in sorted(set(keys)):
            out.write(f"newmtl {k}\nKd {int(k[1:3], 16) / 255:.6f} {int(k[3:5], 16) / 255:.6f} "
                      f"{int(k[5:7], 16) / 255:.6f}\n\n")
    with open(os.path.join(OUT, f"{name}.obj"), "w") as out:
        out.write(f"# {name}: meters, y up\nmtllib {name}.mtl\no {name}\n")
        out.writelines(f"v {x:.5f} {z:.5f} {-y:.5f}\n" for x, y, z in p)     # z up to y up
        order = np.argsort(keys, kind="stable")
        last = None
        for i in order:
            if keys[i] != last:
                out.write(f"usemtl {keys[i]}\n")
                last = keys[i]
            a, b, d = f[i] + 1                                          # OBJ counts from 1
            out.write(f"f {a} {b} {d}\n")
    print(f"{name}.obj: {len(f)} triangles, {len(set(keys))} colors")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    write("shuttle", vehicles.shuttle())
    write("pickup", vehicles.pickup_made())
    write("cyclist", vehicles.cyclist())
    write("pedestrian", [(vehicles.child(0., 0.), None)])          # standing still
    parts, panes = props.shelter()
    write("bus_shelter", [(m, None) for m in parts] + [(m, None) for m in panes])
    write("bench", [(m, None) for m in props.bench()])
