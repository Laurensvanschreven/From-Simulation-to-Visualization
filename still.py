"""Renders a single frame of a scene to a PNG file.

    ./run.sh still.py <scene> <time> [view]

scene: a name from scenes.py; time: the moment to show, in seconds of the recording; view: optionally "behind",
"ahead" or "fixed" instead of the scene's own view. The image is written to out/."""
import os
import sys
from PIL import Image
from view import View

name, t = sys.argv[1], float(sys.argv[2])
side = sys.argv[3] if len(sys.argv) > 3 else None
out = f"out/still_{name}_{t:g}s{'_' + side if side else ''}.png"
os.makedirs("out", exist_ok=True)
Image.fromarray(View(name, side).draw(t)).save(out)
print(out)
