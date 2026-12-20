"""An overview of all twelve scenario types in the JRC data, one still each, as a grid with labels.

    ./run.sh grid.py [block|square]      ->  out/grid_<style>.png, and each tile in out/grid/

block: each tile is a map block floating on white (16:9); square: each tile is filled edge to edge (square).

For every type, one run and one moment are picked automatically: the run of the scene of that type where there is
one (cut-in, junction yield, pedestrian crossing), otherwise the run where the shuttle and the other road user come
closest. The moment is when they are closest, but at least APART, so neither hides the other, and while at least one
of them moves. Each tile is then an ordinary fixed-view scene, made on the fly around that moment."""
import json
import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import scene                                          # also puts the shuttle repository on the path
import scenes
import view
from figures.recorded import KIND
from shuttle_sim.world.scenario import excluded, load_scenario, split_of

# the scenario types in the order of the grid, as named in the shuttle repository's figures/recorded.py
ORDER = ["cut-in", "lane change", "beside shuttle", "car following", "oscillating leader", "static vehicle",
         "junction yield", "bus stop", "pedestrian crossing", "cyclist crossing", "cyclist following", "cyclist oncoming"]
# the types that have a scene in scenes.py use that scene's run, so the grid matches the videos
VIDEO_RUN = {k: scenes.SCENES[n]["run"] for k, n in (("cut-in", "cut_in"), ("junction yield", "intersection"),
                                                        ("pedestrian crossing", "pedestrian"))}
MOVING = 1.0                                          # speed above which a road user counts as moving [m/s]
APART = 5.0                                           # least distance between the two centers [m]
TILE = {"block": (1600, 900), "square": (1080, 1080)}  # the size of one tile [px]


def runs():
    """All usable runs of the JRC data (as listed in the shuttle repository's splits.json) of a known type."""
    with open(os.path.join(scene.REPO, "preprocessing", "recordings", "splits.json")) as f:
        found = set()

        def walk(x):
            if isinstance(x, dict):
                [walk(v) for v in x.values()]
            elif isinstance(x, list):
                [walk(v) for v in x]
            elif isinstance(x, str) and "/" in x:
                found.add(x)
        walk(json.load(f))
    return sorted(r for r in found if KIND.get(r.split("/")[0]) and not excluded(r))


def moment(run):
    """The moment to show for a run: (distance between the two [m], time [s]) of their closest approach that is at
    least APART while one of them moves; (inf, None) if they are hardly on the road at the same time."""
    sc = load_scenario(run, split_of(run))
    e, tr = sc.recorded_ego, sc.agents[0].track
    t = e.t[(e.t >= tr.t[0]) & (e.t <= tr.t[-1])]
    if len(t) < 5:
        return np.inf, None
    gap = np.hypot(np.interp(t, e.t, e.x) - np.interp(t, tr.t, tr.x), np.interp(t, e.t, e.y) - np.interp(t, tr.t, tr.y))
    moving = (np.interp(t, e.t, e.speed) > MOVING) | (np.interp(t, tr.t, tr.speed) > MOVING)
    fine = moving & (gap >= APART)
    fine = fine if fine.any() else moving if moving.any() else np.ones_like(moving)
    i = int(np.argmin(np.where(fine, gap, np.inf)))
    return float(gap[i]), float(t[i])


def choice():
    """The run and moment for every type: {type: (distance, run, time)}."""
    out = {}
    for run in runs():
        k = KIND[run.split("/")[0]]
        gap, t = moment(run)
        if t is None:
            continue
        best = k in VIDEO_RUN and run == VIDEO_RUN[k] or k not in VIDEO_RUN and gap < out.get(k, (np.inf,))[0]
        if best:
            out[k] = (gap, run, t)
    return out


def tile(kind, run, t, style):
    """The still of one type: a fixed-view scene made on the fly, its block centered between the two road users and
    the camera at the diagonal nearest to behind the shuttle."""
    sc = load_scenario(run, split_of(run))
    e, tr = sc.recorded_ego, sc.agents[0].track
    p = np.array([np.interp(t, e.t, e.x), np.interp(t, e.t, e.y)])
    q = np.array([np.interp(t, tr.t, tr.x), np.interp(t, tr.t, tr.y)])
    mid, spread = (p + q) / 2, np.abs(q - p).max()
    half = spread / 2 + 11 if style == "block" else spread / 2 + 34
    yaw = np.degrees(np.interp(t, e.t, np.unwrap(e.yaw)))
    name = "grid_" + kind.replace(" ", "_")
    scenes.SCENES[name] = dict(run=run, start=t - 3, end=t + 1, view="fixed", camera=float(45 + 90 * np.round((yaw + 140 - 45) / 90)),
                               block=(mid[0] - half, mid[0] + half, mid[1] - half, mid[1] + half))
    v = view.View(name, size=TILE[style])
    if style == "square":                             # edge to edge: zoom in on the middle of a larger block
        v.scale, v.lift = spread * .42 + 7.5, 0.
    return Image.fromarray(v.draw(t))


def main():
    style = sys.argv[1] if len(sys.argv) > 1 else "block"
    picked = choice()
    os.makedirs("out/grid", exist_ok=True)
    tiles = []
    for k in ORDER:
        gap, run, t = picked[k]
        print(f"{k:20} {run:60} t={t:5.1f} s  gap {gap:4.1f} m", flush=True)
        img = tile(k, run, t, style)
        img.save(f"out/grid/{style}_{k.replace(' ', '_')}.png")
        tiles.append(img)
    w, h = TILE[style]
    font = ImageFont.load_default(size=46)
    pad, label = 30, 80                               # the grid: space between tiles, room for a label [px]
    sheet = Image.new("RGB", (4 * w + 5 * pad, 3 * (h + label) + 4 * pad), "white")
    d = ImageDraw.Draw(sheet)
    for i, (k, img) in enumerate(zip(ORDER, tiles)):
        x, y = pad + (i % 4) * (w + pad), pad + (i // 4) * (h + label + pad)
        sheet.paste(img, (x, y))
        d.text((x + w / 2, y + h + 14), k, fill="#333333", font=font, anchor="ma")
    out = f"out/grid_{style}.png"
    sheet.save(out)
    print(out)


if __name__ == "__main__":
    main()
