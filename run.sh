#!/bin/sh
# runs a script of this folder with its own temporary environment: ./run.sh still.py cut_in 27
# the shuttle code: SHUTTLE_REPO, or its folder next to this one (scene.py)
cd "$(dirname "$0")" || exit 1
REPO=${SHUTTLE_REPO:-$(ls -d ../From-Proving-Ground-to-Simulation-* ../av-shuttle-smartcity 2>/dev/null | head -1)}
exec uv run --no-project --managed-python --python 3.11 \
  --with-requirements "$REPO/requirements.txt" --with pyvista python "$@"
