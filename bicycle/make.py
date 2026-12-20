"""The bicycle model animation: on the left the model as a diagram with its symbols (diagram.py), on the right the
3D shuttle driving the same drive, its wheels steered the way they roll (model3d.py). For teaching the model.

./run.sh bicycle/make.py               ->  bicycle/out/bicycle_model.mp4
./run.sh bicycle/make.py 9.5 26        ->  stills at those times, bicycle/out/frame_<t>s.png"""
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from bike import DURATION, FPS, HERE

DIVIDER = "#e1e4e8"                # the line between the two halves


def side_by_side(left, right):
    """The two halves as one image, with a thin dividing line."""
    img = np.concatenate([left, right], axis=1)
    img[:, left.shape[1] - 1:left.shape[1] + 1] = [int(DIVIDER[i:i + 2], 16) for i in (1, 3, 5)]
    return img


def render(job):
    """Renders some frames as PNG files into `folder` (None: stills into bicycle/out/); runs in its own process."""
    folder, frames = job
    from PIL import Image
    import diagram
    from bike import Motion
    from model3d import Stage
    motion = Motion()
    stage = Stage(motion)
    for i, t in frames:
        img = side_by_side(diagram.picture(motion, t), stage.picture(t))
        Image.fromarray(img).save(f"{folder}/{i:05d}.png" if folder else f"{HERE}/out/frame_{t:g}s.png",
                                  compress_level=1)


def main():
    os.makedirs(f"{HERE}/out", exist_ok=True)
    if len(sys.argv) > 1:
        render((None, [(0, float(t)) for t in sys.argv[1:]]))
        return
    frames = list(enumerate(np.arange(0, DURATION, 1 / FPS)))
    n = min(6, os.cpu_count() or 1)
    out = f"{HERE}/out/bicycle_model.mp4"
    with tempfile.TemporaryDirectory() as folder:
        with ProcessPoolExecutor(n, mp_context=get_context("spawn")) as pool:
            list(pool.map(render, [(folder, frames[k::n]) for k in range(n)]))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{folder}/%05d.png",
                        "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709",
                        "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                        "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", out], check=True)
    print(out, len(frames), "frames")


if __name__ == "__main__":
    main()
