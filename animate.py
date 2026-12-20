"""Renders a scene as a video at real speed.

    ./run.sh animate.py <scene> [--start s] [--end s] [--view behind|ahead|fixed] [--fps 30]

scene is a name from scenes.py; --start, --end and --view override the scene's own values. The frames are rendered
in parallel processes, each with its own copy of the scene, and joined into out/<scene>[_<view>].mp4 with ffmpeg."""
import argparse
import os
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from PIL import Image


def render(job):
    """Renders some of the frames into a folder as numbered PNG files; runs in its own process."""
    name, side, folder, frames = job
    from view import View
    v = View(name, side)
    for i, t in frames:
        Image.fromarray(v.draw(t)).save(f"{folder}/{i:05d}.png", compress_level=1)


if __name__ == "__main__":
    from scenes import SCENES
    p = argparse.ArgumentParser()
    p.add_argument("scene", choices=SCENES)
    p.add_argument("--start", type=float)
    p.add_argument("--end", type=float)
    p.add_argument("--view", choices=("ahead", "behind", "fixed"))
    p.add_argument("--fps", type=int, default=30)
    a = p.parse_args()
    start = SCENES[a.scene]["start"] if a.start is None else a.start
    end = SCENES[a.scene]["end"] if a.end is None else a.end
    frames = list(enumerate(np.arange(start, end, 1 / a.fps)))      # (frame number, time in the recording)
    n = min(6, os.cpu_count() or 1)                                  # processes; each one builds the scene once
    os.makedirs("out", exist_ok=True)
    out = f"out/{a.scene}{'_' + a.view if a.view else ''}.mp4"
    with tempfile.TemporaryDirectory() as folder:
        with ProcessPoolExecutor(n, mp_context=get_context("spawn")) as pool:
            # every n-th frame to each process, so they all finish at about the same time
            list(pool.map(render, [(a.scene, a.view, folder, frames[k::n]) for k in range(n)]))
        # H.264 in standard video colors (BT.709), playable everywhere, with high quality (crf 16)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", f"{folder}/%05d.png",
                        "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709",
                        "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                        "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", out], check=True)
    print(out, len(frames), "frames")
