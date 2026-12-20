#!/bin/sh
# Runs a script with Blender available as a Python package (bpy), in a temporary environment. The first run downloads
# Blender (several hundred MB). Example: ./blender/get.sh blender/render.py out.png scene.npz
exec uv run --no-project --managed-python --python 3.11 --extra-index-url https://download.blender.org/pypi/ \
  --index-strategy unsafe-best-match --with bpy==4.5.9 --with pillow python "$@"
