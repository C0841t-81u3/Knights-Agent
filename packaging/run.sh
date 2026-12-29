#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PYTHON=${PYTHON:-python3}
VENV="$ROOT/.venv"

if [ ! -x "$VENV/bin/knights" ]; then
    "$PYTHON" -m venv "$VENV"
    "$VENV/bin/python" -m pip install --upgrade pip
    "$VENV/bin/python" -m pip install "$ROOT"/wheels/*.whl
fi

if [ -x "$ROOT/knights-provider-ui" ]; then
    UI="$ROOT/knights-provider-ui"
else
    UI="$ROOT/Knights Provider Setup.app/Contents/MacOS/knights-provider-ui"
fi

export KNIGHTS_EXECUTABLE="$VENV/bin/knights"
exec "$UI"
