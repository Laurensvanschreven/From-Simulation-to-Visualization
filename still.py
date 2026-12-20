"""One still:  ./run.sh still.py <scene> <time> [view]      (the scenes: scenes.py)"""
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
