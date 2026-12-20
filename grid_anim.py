"""The scenario grid of grid.py, moving: all twelve scenario types as tiles on white, each playing its own run around
the moment grid.py picked, SPEED times as fast as recorded.

    ./run.sh grid_anim.py tiles | loop | tour | all

Two videos:
  out/grid/grid_loop.mp4   the grid as a seamless loop: each tile loops with a short crossfade, every tile on its own
                           phase, so they do not all restart at once
  out/grid/tour.mp4        a camera tour that starts on the grid's first frame, zooms into the first example (EXAMPLES),
                           pans to the second and the third, and zooms out; it ends on the grid's first frame again, so
                           it can be followed by the loop without a visible cut

While an example fills the screen, it plays its own full-resolution clip around its interaction, with a camera that
comes closer and follows the action. During the moves it dissolves from and back into its tile, both at the tile's
framing, so the switch is not seen. The moves have motion blur.

Each tile and example is rendered once to a folder of frames under out/grid_anim/ ("tiles" does only that); the
videos are then put together from those frames, so they can be changed and remade quickly. Times below are seconds
of the recording unless they say video seconds."""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "out", "grid_anim")
FPS, SPEED = 30, 1.6                   # frames per second; the recordings play this many times as fast
STEP = SPEED / FPS                     # recording seconds per video frame
LOOP, FADE = 8.0, 1.0                  # each tile loops over LOOP seconds, its end crossfading into its start over FADE
BEFORE = 4.5                           # a tile's clip starts this long before grid.py's moment
WINDOW = {"cut-in": 17.5}              # clips that start at a set time instead
MAX_HALF = 22.0                        # largest half size of a tile's block [m]; faster road users pop in and out at
                                       # its edge
MARGIN = 6.0                           # the block reaches this far around both road users, all through the clip [m]
LOW = (640, 360)                       # the size the tiles are rendered at [px]
OUT = (1920, 1080)                     # the videos [px]
HI = OUT                               # the size the examples are rendered at: full screen
# the grid: columns, rows, tile width, gaps between tiles, label height, label font size [px]
COLS, ROWS, CELL_W, GAP_X, GAP_Y, LABEL_H, FONT = 4, 3, 476, 0, 18, 34, 23
INK = "#333333"                        # the labels
EXAMPLES = ["junction yield", "cut-in", "pedestrian crossing"]   # the tiles the tour visits, in order
# when each example's time on screen starts in its recording: the car coming in and the shuttle yielding; the car
# passing, merging in front and the shuttle stopping; the child stepping out and the shuttle stopping
EXAMPLE = {"junction yield": 18.0, "cut-in": 15.6, "pedestrian crossing": 15.0}
CLOSER = {"junction yield": 1.5, "cut-in": 1.3, "pedestrian crossing": 2.6}   # how much each example's camera zooms in
ZOOM_V, PAN_V, OUT_V = 1.0, 1.1, 1.0   # how long the tour's zoom in, pans and zoom out take [video seconds]
TOUR_LOOPS = 5                         # the tour lasts this many loops, so it ends where the grid loop starts
DISSOLVE = .55                         # tile and example dissolve during this share of a move, at the example's end
ZOOM_FILL = .965                       # zoomed in, a tile and its label fill this share of the picture's height
LABEL_GROWTH = .6                      # a label grows with the zoom to this power: readable, but not huge
FOLLOW_RAMP = 1.4                      # an example's camera glides to the action and back over this many seconds
FOLLOW_SMOOTH = 1.5                    # it follows the middle of the two road users, smoothed over this many seconds
FOLLOW_MAX = 30.0                      # and stays within this distance of the tile's own framing [m]
BLUR_N, SHUTTER = 24, .5               # motion blur during the moves: sub-frames per frame, spread over this share of
                                       # a frame


def picks():
    """The run, clip start and moment of every type, {type: (run, start, moment)}, from grid.py's choice; saved to
    picks.json the first time, as the choice takes a while."""
    path = os.path.join(CACHE, "picks.json")
    if not os.path.exists(path):
        import grid
        from shuttle_sim.world.scenario import load_scenario, split_of
        out = {}
        for k, (gap, run, t) in grid.choice().items():
            sc = load_scenario(run, split_of(run))
            e, tr = sc.recorded_ego, sc.agents[0].track
            lo, hi = max(e.t[0], tr.t[0]), min(e.t[-1], tr.t[-1])
            start = float(np.clip(WINDOW.get(k, t - BEFORE), lo, max(lo, hi - LOOP - FADE)))
            out[k] = (run, start, float(t))
        os.makedirs(CACHE, exist_ok=True)
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
    with open(path) as f:
        return json.load(f)


def folder(kind, size, example=False):
    """Where the frames of a tile (or of an example's clip) of this size are kept."""
    return os.path.join(CACHE, ("ex_" if example else "") + f"{kind.replace(' ', '_')}_{size[0]}")


N_TILE = int(np.ceil((LOOP + FADE) / STEP))            # frames of a tile's clip
N_LOOP = int(round(LOOP / STEP))                       # frames of its loop


def moves():
    """How long the tour's zoom in, pans and zoom out take, in recording seconds."""
    return ZOOM_V * SPEED, PAN_V * SPEED, OUT_V * SPEED


def hold_time():
    """How long the tour holds on each example: what the moves leave of TOUR_LOOPS loops, shared equally."""
    zoom, pan, out_ = moves()
    return (TOUR_LOOPS * LOOP - zoom - out_ - pan * (len(EXAMPLES) - 1)) / len(EXAMPLES)


def pad():
    """How far an example's clip reaches before and after its time on screen, so it also plays during the
    dissolves."""
    return DISSOLVE * max(moves()) + 2 * STEP


def n_example():
    """Frames of an example's clip."""
    return int(np.ceil((hold_time() + 2 * pad()) / STEP)) + 1


def render_tile(job):
    """Renders every frame of one tile's clip into its folder, framed as grid.py frames it (block style, at any 16:9
    size); or, with `example`, of an example's clip at that framing, its camera coming closer to the action while it
    is on screen. Runs in its own process."""
    kind, size, example = job
    import scenes
    import view
    from shuttle_sim.world.scenario import load_scenario, split_of
    run, start, t = picks()[kind]
    sc = load_scenario(run, split_of(run))
    e, tr = sc.recorded_ego, sc.agents[0].track
    span = np.arange(start, start + LOOP + FADE, .1)        # the block holds both road users all through the clip
    pts = np.vstack([np.column_stack([np.interp(span, e.t, e.x), np.interp(span, e.t, e.y)]),
                     np.column_stack([np.interp(span, tr.t, tr.x), np.interp(span, tr.t, tr.y)])])
    lo, hi = pts.min(0), pts.max(0)
    mid, half = (lo + hi) / 2, min(max(hi - lo) / 2 + MARGIN, MAX_HALF)
    yaw = np.degrees(np.interp(t, e.t, np.unwrap(e.yaw)))
    if example:
        start, n = EXAMPLE[kind] - pad(), n_example()
    else:
        n = N_TILE
    name = ("ex_" if example else "grid_") + kind.replace(" ", "_")
    scenes.SCENES[name] = dict(run=run, start=start, end=start + n * STEP, view="fixed",
                               camera=float(45 + 90 * np.round((yaw + 140 - 45) / 90)),
                               block=(mid[0] - half, mid[0] + half, mid[1] - half, mid[1] + half))
    v = (_follow_view() if example else view.View)(name, size=size)
    v.pop_subject = True
    if example:
        v.follow_from(e, tr, EXAMPLE[kind], hold_time(), mid, half, CLOSER.get(kind, 1.))
    out = folder(kind, size, example)
    os.makedirs(out, exist_ok=True)
    for i in range(n):
        path = f"{out}/{i:05d}.png"
        if not os.path.exists(path):
            Image.fromarray(v.draw(float(start + i * STEP))).save(path, compress_level=1)
    return kind


def _follow_view():
    """The View class for the examples' clips, made inside a function so view.py is only imported where needed."""
    import view

    class Follow(view.View):
        """A fixed view whose block glides along with the action, and closer, while the example is on screen, and
        is at the tile's own framing before and after, so the dissolves from and into the tile show no jump."""
        follow = None

        def follow_from(self, e, tr, t0, hold, mid, half, closer):
            t = np.arange(t0 - 5, t0 + hold + 5, .05)
            s = np.column_stack([np.interp(t, e.t, e.x), np.interp(t, e.t, e.y)])
            o = np.column_stack([np.interp(t, tr.t, tr.x), np.interp(t, tr.t, tr.y)])
            d = (o - s) / 2
            n = np.linalg.norm(d, axis=1, keepdims=True)
            target = s + d * np.minimum(1, (half / closer - 4) / np.maximum(n, 1e-6))   # the middle, the shuttle kept in
            k = int(FOLLOW_SMOOTH / .05)
            padded = np.pad(target, ((k, k), (0, 0)), mode="edge")
            target = np.column_stack([np.convolve(padded[:, j], np.ones(2 * k + 1) / (2 * k + 1), "valid")
                                      for j in (0, 1)])
            u = t - t0
            w = np.array([ease(x / FOLLOW_RAMP) * ease((hold - x) / FOLLOW_RAMP) for x in u])
            shift = (target - mid) * w[:, None]
            n = np.linalg.norm(shift, axis=1, keepdims=True)
            shift *= np.minimum(1, FOLLOW_MAX / np.maximum(n, 1e-6))
            zoom = 1 + w * (closer - 1)
            self.follow = (t, mid[0] + shift[:, 0], mid[1] + shift[:, 1], half / zoom, zoom)
            self.base = (self.scale, self.lift)

        def bounds(self, t):
            if self.follow is None:
                return super().bounds(t)
            ts, x, y, half, _ = self.follow
            cx, cy, h = np.interp(t, ts, x), np.interp(t, ts, y), np.interp(t, ts, half)
            return cx - h, cx + h, cy - h, cy + h

        def draw(self, t):
            if self.follow is not None:                 # closer: the camera zooms as the block shrinks
                z = float(np.interp(t, self.follow[0], self.follow[4]))
                self.scale, self.lift = self.base[0] / z, self.base[1] / z
            return super().draw(t)
    return Follow


def tiles(size=LOW, kinds=None, example=False):
    """Renders the tiles (or, with `example`, the examples' clips) of the given types that are not rendered yet, in
    parallel."""
    import grid
    kinds = kinds or grid.ORDER
    need = n_example() if example else N_TILE
    todo = [k for k in kinds if len(os.listdir(folder(k, size, example))
                                    if os.path.isdir(folder(k, size, example)) else []) < need]
    if todo:
        with ProcessPoolExecutor(min(6, os.cpu_count() or 1), mp_context=get_context("spawn")) as pool:
            for k in pool.map(render_tile, [(k, size, example) for k in todo]):
                print("example" if example else "tile", k, flush=True)


class Tile:
    """One tile's rendered frames as an endless loop: at(u) gives the picture at clip time u, with the clip's end
    crossfaded into its start over FADE seconds, so the loop has no visible cut."""

    def __init__(self, kind, size=LOW):
        self.dir = folder(kind, size)

    def frame(self, i):
        """Frame i of the clip."""
        return Image.open(f"{self.dir}/{i:05d}.png").convert("RGB")

    def at(self, u):
        u = u % LOOP
        i = min(int(np.floor(u / STEP)), N_LOOP - 1)
        if u >= FADE:
            return self.frame(i)
        return Image.blend(self.frame(min(i + N_LOOP, N_TILE - 1)), self.frame(i), u / FADE)   # the clip's end fading
                                                                                               # into its start


class Example:
    """An example's rendered clip: at(t) gives its picture at tour time t, its time on screen starting at t0."""

    def __init__(self, kind, t0):
        self.dir, self.t0, self.n = folder(kind, HI, True), t0, n_example()

    def at(self, t):
        i = int(np.clip(np.round((t - self.t0 + pad()) / STEP), 0, self.n - 1))
        return Image.open(f"{self.dir}/{i:05d}.png").convert("RGB")


def layout():
    """Where each tile is in the video's picture, {type: (x, y, w, h)} [px], centered, with room for a label below."""
    import grid
    h = CELL_W * 9 // 16
    width = COLS * CELL_W + (COLS - 1) * GAP_X
    height = ROWS * (h + LABEL_H) + (ROWS - 1) * GAP_Y
    x0, y0 = (OUT[0] - width) // 2, (OUT[1] - height) // 2
    return {k: (x0 + (i % COLS) * (CELL_W + GAP_X), y0 + (i // COLS) * (h + LABEL_H + GAP_Y), CELL_W, h)
            for i, k in enumerate(grid.ORDER)}


def plan():
    """The tour as a list of pieces (start, end, camera at the start, camera at the end, "zoom", "hold" or "pan").
    It lasts TOUR_LOOPS loops; the holds take what the moves leave. A camera is (center x, center y, zoom)."""
    places = layout()
    over = (OUT[0] / 2, OUT[1] / 2, 1.0)

    def on(k):
        """The camera that shows tile k with its label under it, filling ZOOM_FILL of the picture's height."""
        x, y, w, h = places[k]
        return (x + w / 2, y + (h + LABEL_H) / 2, ZOOM_FILL * OUT[1] / (h + LABEL_H))
    zoom, pan, out_ = moves()
    hold = hold_time()
    pieces, t = [(0., zoom, over, on(EXAMPLES[0]), "zoom")], zoom
    for n, k in enumerate(EXAMPLES):
        pieces.append((t, t + hold, on(k), on(k), "hold"))
        t += hold
        if n + 1 < len(EXAMPLES):
            pieces.append((t, t + pan, on(k), on(EXAMPLES[n + 1]), "pan"))
            t += pan
    pieces.append((t, t + out_, on(EXAMPLES[-1]), over, "zoom"))
    return pieces


def phases():
    """Each tile's own start within its loop, so the tiles do not all restart at once. The grid loop and the tour use
    the same, so the tour starts and ends exactly as the loop does."""
    import grid
    return {k: (i * 5.3) % LOOP for i, k in enumerate(grid.ORDER)}


def ease(u):
    """Eases from 0 to 1 as u goes from 0 to 1, strongly (quartic): slow at the start, fast through the middle, slow
    into place."""
    u = float(np.clip(u, 0., 1.))
    return 8 * u ** 4 if u < .5 else 1 - 8 * (1 - u) ** 4


def camera(t, pieces):
    """The tour's camera at time t: (center x, center y, zoom), eased within the piece t falls in."""
    for start, end, a, b, kind in pieces:
        if t <= end:
            break
    e = ease((t - start) / (end - start))
    zoom = np.exp((1 - e) * np.log(a[2]) + e * np.log(b[2]))
    return a[0] + (b[0] - a[0]) * e, a[1] + (b[1] - a[1]) * e, zoom


class Frames:
    """Puts together the video's pictures from the rendered tiles and examples: picture(t, camera) is the grid, with
    labels, as the camera sees it at time t."""

    def __init__(self, tour=False):
        import grid
        self.places, self.offsets = layout(), phases()
        self.low = {k: Tile(k) for k in grid.ORDER}
        self.examples = {}
        if tour:
            pieces = plan()
            holds = [p for p in pieces if p[4] == "hold"]
            for k, (h0, h1, *_), (before, after) in zip(EXAMPLES, holds, self.gaps(pieces)):
                self.examples[k] = (Example(k, h0), h0, h1, before, after)
        self.fonts = {}

    @staticmethod
    def gaps(pieces):
        """For each hold of the tour: how long the moves before and after it take [s]."""
        out = []
        for i, p in enumerate(pieces):
            if p[4] == "hold":
                out.append((pieces[i - 1][1] - pieces[i - 1][0], pieces[i + 1][1] - pieces[i + 1][0]))
        return out

    def font(self, size):
        """The label font at this size, loaded once."""
        if size not in self.fonts:
            self.fonts[size] = ImageFont.load_default(size=size)
        return self.fonts[size]

    def source(self, k, t):
        """What tile k shows at tour time t: its looping tile, its example's clip while the tour is there, or the
        two dissolving into each other."""
        tile = lambda: self.low[k].at(t + self.offsets[k])
        if k not in self.examples:
            return tile()
        ex, h0, h1, before, after = self.examples[k]
        w = min(ease((t - h0) / (DISSOLVE * before) + 1), ease((h1 - t) / (DISSOLVE * after) + 1))
        if w <= 0:
            return tile()
        clip = ex.at(t)
        if w >= 1:
            return clip
        return Image.blend(tile().resize(HI, Image.BILINEAR), clip, w)

    def picture(self, t, cam=(OUT[0] / 2, OUT[1] / 2, 1.0)):
        cx, cy, s = cam
        W, H = OUT
        img = Image.new("RGB", OUT, "white")
        d = ImageDraw.Draw(img)
        for k, (x, y, w, h) in self.places.items():
            sx, sy, sw, sh = (x - cx) * s + W / 2, (y - cy) * s + H / 2, w * s, h * s
            label = sy + sh + 6 * s
            if sx > W or sy > H or sx + sw < 0 or label < 0:
                continue
            x0, y0, x1, y1 = max(sx, 0), max(sy, 0), min(sx + sw, W), min(sy + sh, H)
            if x1 - x0 >= 1 and y1 - y0 >= 1:
                src = self.source(k, t)
                fx, fy = src.width / sw, src.height / sh
                box = ((x0 - sx) * fx, (y0 - sy) * fy, (x1 - sx) * fx, (y1 - sy) * fy)
                size = (int(round(x1 - x0)), int(round(y1 - y0)))
                img.paste(src.resize(size, Image.LANCZOS if s < 1.2 else Image.BILINEAR, box=box),
                          (int(round(x0)), int(round(y0))))
            if label < H:
                d.text((sx + sw / 2, label), k, fill=INK, font=self.font(int(round(FONT * s ** LABEL_GROWTH))),
                       anchor="ma")
        return img


def loop():
    """Makes out/grid/grid_loop.mp4, rendering the tiles first if needed."""
    tiles()
    f = Frames()
    os.makedirs(os.path.join(HERE, "out", "grid"), exist_ok=True)
    out = os.path.join(HERE, "out", "grid", "grid_loop.mp4")
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(N_LOOP):
            f.picture(i * STEP).save(f"{tmp}/{i:05d}.png", compress_level=1)
        encode(tmp, out)
    print(out)


def tour():
    """Makes out/grid/tour.mp4, rendering the tiles and the examples' clips first if needed."""
    tiles()
    tiles(HI, EXAMPLES, example=True)
    f, pieces = Frames(tour=True), plan()
    n = int(round(pieces[-1][1] / STEP))
    out = os.path.join(HERE, "out", "grid", "tour.mp4")
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(n + 1):                           # the last frame equals the grid loop's first
            t = i * STEP
            subs = [float(np.clip(t + o * STEP, 0, pieces[-1][1])) for o in np.linspace(-SHUTTER / 2, SHUTTER / 2, BLUR_N)]
            cams = [camera(s, pieces) for s in subs]
            if np.allclose(cams[0], cams[-1]):           # the camera stands still: no blur
                img = f.picture(t, camera(t, pieces))
            else:                                        # motion blur: the average of sub-frames around this one
                acc = np.zeros((OUT[1], OUT[0], 3))
                for s, c in zip(subs, cams):
                    acc += np.asarray(f.picture(s, c), dtype=float)
                img = Image.fromarray(np.round(acc / BLUR_N).astype(np.uint8))
            img.save(f"{tmp}/{i:05d}.png", compress_level=1)
        encode(tmp, out)
    print(out, f"{n / FPS:.1f} s")


def encode(tmp, out):
    """Joins the numbered PNG frames in `tmp` into an H.264 video `out`."""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/%05d.png",
                    "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709",
                    "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                    "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", out], check=True)


if __name__ == "__main__":
    sys.path.insert(0, HERE)

    def every():
        loop()
        tour()
    {"tiles": tiles, "loop": loop, "tour": tour, "all": every}[sys.argv[1] if len(sys.argv) > 1 else "all"]()
