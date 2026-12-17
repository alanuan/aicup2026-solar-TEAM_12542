#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -z "${PYTHON:-}" ]; then
    if python3 -c 'import numpy, PIL' >/dev/null 2>&1; then
        PYTHON=python3
    elif [ -x "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3" ]; then
        PYTHON="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"
    else
        echo 'Set PYTHON to a Python interpreter with numpy and Pillow installed.' >&2
        exit 1
    fi
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
exec "$PYTHON" baseline.py "$@"
