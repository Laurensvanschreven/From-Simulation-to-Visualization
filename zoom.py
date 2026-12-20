"""A zoom from the whole map into a scene, as in a game: the flat map seen from above comes closer, the world
around the scene's block fades away, the block tilts into the scene's view, and the recording plays.
./run.sh zoom.py <scene> [--fps 30] [--intro]   ->  out/<scene>_zoom.mp4 (--intro: only the zoom, no recording)"""
import argparse
import os
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from PIL import Image, ImageDraw

import colors

SIZE = (1920, 1080)
SS = 2                                   # the flat map is drawn this many times larger, then shrunk: smooth edges
HOLD, ZOOM, FADE, TILT = .8, 3.2, .6, 1.8   # [s]: the whole map, the zoom, the world fading away, the tilt
ROUTE_W, BLIP_R = 7, 11                  # the shuttle's route and its start on the map [px]
ROUTE_FADE = .35                         # the route fades out in this last part of the zoom
LAND_ROOM = 22.                          # land around the roads [m]


def ease(x):
    """0 to 1, slow at both ends."""
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def rings(shape):
    """Its polygons as (exterior, holes), largest first: one inside another's hole comes after it."""
    from scene import polygons
    out = [(np.asarray(p.exterior.coords), [np.asarray(h.coords) for h in p.interiors], p.bounds)
           for p in polygons(shape) if p.area > .01]
    return sorted(out, key=lambda r: -(r[2][2] - r[2][0]) * (r[2][3] - r[2][1]))


class FlatMap:
    """The whole map, flat, in the colors of the 3D scenes."""

    def __init__(self, route):
        import scene
        import stencils
        from shapely.geometry import box
        from shapely.ops import unary_union
        m = scene.load_map()
        road = scene.road_surface_curbed(m)
        walk = unary_union([scene.lane_shapes(m, "Sidewalk"), scene.lane_shapes(m, "Curb")]).difference(road)
        x0, y0, x1, y1 = road.bounds
        area = box(x0 - 5, y0 - 5, x1 + 5, y1 + 5)
        white, yellow = scene.painted(area)
        white = white.union(stencils.painted(area))
        land = road.union(walk).buffer(LAND_ROOM * 1.6).buffer(-LAND_ROOM * .6)
        self.layers = [(colors.GRASS, rings(land)), (colors.ROAD, rings(road)), (colors.TILES[0], rings(walk)),
                       (colors.LINES, rings(white)), (colors.ZIGZAG, rings(yellow))]
        self.bounds = land.bounds
        self.route = route

    def draw(self, center, half_height, route_alpha):
        """The map with `center` [m] in the middle, `half_height` [m] from the middle to the top."""
        w, h = SIZE[0] * SS, SIZE[1] * SS
        k = h / 2 / half_height
        cx, cy = center
        view = (cx - w / 2 / k, cy - h / 2 / k, cx + w / 2 / k, cy + h / 2 / k)

        def px(xy):
            return [((x - cx) * k + w / 2, h / 2 - (y - cy) * k) for x, y in xy]

        img = Image.new("RGB", (w, h), colors.BACKGROUND)
        for color, polys in self.layers:
            mask = Image.new("L", (w, h), 0)
            d = ImageDraw.Draw(mask)
            for outer, holes, (a, b, c, e) in polys:
                if c < view[0] or a > view[2] or e < view[1] or b > view[3] or (c - a) * k < .5 and (e - b) * k < .5:
                    continue
                d.polygon(px(outer), fill=255)
                for hole in holes:
                    d.polygon(px(hole), fill=0)
            img.paste(color, mask=mask)
        img = img.resize(SIZE, Image.LANCZOS)
        if route_alpha > 0:
            over = Image.new("RGBA", SIZE, (0, 0, 0, 0))
            d = ImageDraw.Draw(over)
            p = [(x / SS, y / SS) for x, y in px(self.route)]
            a = int(255 * route_alpha)
            d.line(p, fill=(12, 12, 12, a), width=ROUTE_W + 4, joint="curve")
            d.line(p, fill=colors.MARKER + f"{a:02x}", width=ROUTE_W, joint="curve")
            (x, y), r = p[0], BLIP_R
            d.ellipse((x - r - 2, y - r - 2, x + r + 2, y + r + 2), fill=(12, 12, 12, a))
            d.ellipse((x - r, y - r, x + r, y + r), fill=colors.MARKER + f"{a:02x}")
            img = Image.alpha_composite(img.convert("RGBA"), over).convert("RGB")
        return img


def camera(az, el, focal, scale):
    """(position, focal point, view up) seen from compass side az, el above the horizon [deg]."""
    a, e = np.radians(az), np.radians(el)
    d = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    up = np.cross(d, (-np.sin(a), np.cos(a), 0))
    return [tuple(np.asarray(focal) + 120 * d), tuple(focal), tuple(up)], scale


def intro(name, fps, folder):
    """The zoom's frames into `folder`, 00000.png on; returns how many."""
    from view import View
    v = View(name)
    start = v.scene["start"]
    v.draw(start)
    x0, x1, y0, y1 = v.bounds(start)
    px, py = ((x0 + x1) / 2, (y0 + y1) / 2) if v.fixed else v.pose(0, start)[:2]     # what draw() put at the origin
    block = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    top = max((y1 - y0) / 2, (x1 - x0) / 2 * 9 / 16) * 1.06
    focal_top = (block[0] - px, block[1] - py, 0.)

    def shot(az, el, focal, scale):
        v.pl.camera_position, v.pl.camera.parallel_scale = camera(az, el, focal, scale)
        v.pl.camera.clipping_range = (20, 250)
        v.pl.render()
        return Image.fromarray(v.pl.screenshot(None, return_img=True)).convert("RGB")

    tr = v.tracks[0]
    on = (tr.t >= start) & (tr.t <= v.scene["end"])
    flat = FlatMap(np.column_stack([tr.x[on], tr.y[on]]))
    b = flat.bounds
    whole = max((b[3] - b[1]) / 2, (b[2] - b[0]) / 2 * 9 / 16) * 1.04
    middle = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    seen_top = shot(-90, 90, focal_top, top)

    frames = []
    for i in range(int(HOLD * fps)):
        frames.append(flat.draw(middle, whole, 1.))
    n = int(ZOOM * fps)
    for i in range(n):
        f = ease((i + 1) / n)
        s = np.exp(np.log(whole) + f * (np.log(top) - np.log(whole)))
        c = block + (middle - block) * (s - top) / (whole - top)     # the block comes to the middle as it grows
        frames.append(flat.draw(c, s, float(np.clip((1 - f) / ROUTE_FADE, 0, 1))))
    last = flat.draw(block, top, 0.)
    n = int(FADE * fps)
    for i in range(n):
        frames.append(Image.blend(last, seen_top, float(ease((i + 1) / n))))
    n = int(TILT * fps)
    turn = (v.az + 90 + 180) % 360 - 180                            # from looking north, the short way round
    goal = (0., 0., v.lift)
    for i in range(n):
        f = float(ease((i + 1) / n))
        focal = tuple(np.asarray(focal_top) + f * (np.asarray(goal) - focal_top))
        frames.append(shot(-90 + f * turn, 90 - f * (90 - 33), focal, np.exp(np.log(top) + f * np.log(v.scale / top))))
    for i, img in enumerate(frames):
        img.save(f"{folder}/{i:05d}.png", compress_level=1)
    return len(frames)


def main():
    from scenes import SCENES
    from animate import render
    p = argparse.ArgumentParser()
    p.add_argument("scene", choices=SCENES)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--intro", action="store_true")
    a = p.parse_args()
    c = SCENES[a.scene]
    os.makedirs("out", exist_ok=True)
    out = f"out/{a.scene}_zoom{'_intro' if a.intro else ''}.mp4"
    with tempfile.TemporaryDirectory() as folder:
        k = intro(a.scene, a.fps, folder)
        if not a.intro:
            frames = [(k + i, t) for i, t in enumerate(np.arange(c["start"], c["end"], 1 / a.fps))]
            n = min(6, os.cpu_count() or 1)
            with ProcessPoolExecutor(n, mp_context=get_context("spawn")) as pool:
                list(pool.map(render, [(a.scene, None, folder, frames[j::n]) for j in range(n)]))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", f"{folder}/%05d.png",
                        "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709",
                        "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                        "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", out], check=True)
    print(out)


if __name__ == "__main__":
    main()
