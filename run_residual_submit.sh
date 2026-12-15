#!/bin/sh
set -eu
cd "$(dirname "$0")"
export MPLCONFIGDIR="$PWD/.venv/mpl"
if [ "$(uname)" = Darwin ]; then
    for dir in .venv/lib/python*/site-packages/sklearn/.dylibs; do
        if [ -f "$dir/libomp.dylib" ]; then
            export DYLD_LIBRARY_PATH="$PWD/$dir${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
        fi
    done
fi
exec .venv/bin/python residual_submit.py "$@"
