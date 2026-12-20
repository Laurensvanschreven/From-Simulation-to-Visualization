#!/bin/sh
# Runs a Python script of this repository in a temporary environment with all its dependencies, so nothing has to be
# installed by hand (only uv). Example: ./run.sh still.py cut_in 20
#
# The road is read through the shuttle model's code, so its dependencies are installed as well. That repository is
# taken from SHUTTLE_REPO if set, otherwise from a folder next to this one.
cd "$(dirname "$0")" || exit 1
REPO=${SHUTTLE_REPO:-$(ls -d ../From-Proving-Ground-to-Simulation-* 2>/dev/null | head -1)}
exec uv run --no-project --managed-python --python 3.11 \
  --with-requirements "$REPO/requirements.txt" --with pyvista python "$@"
