#!/bin/sh
# runs a script with Blender as a Python package (bpy), in its own temporary environment
exec uv run --no-project --managed-python --python 3.11 --extra-index-url https://download.blender.org/pypi/ \
  --index-strategy unsafe-best-match --with bpy==4.5.9 --with pillow python "$@"
