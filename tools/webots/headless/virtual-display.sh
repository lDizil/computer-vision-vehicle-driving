#!/usr/bin/env bash
set -euo pipefail
if [[ $(uname -s) != Linux || -n ${DISPLAY:-} || $# -eq 0 ]]; then
    printf '%s\n' 'Expected Linux in an isolated container without a host DISPLAY, followed by a command.' >&2
    exit 2
fi
export DISPLAY=:77 QT_QPA_PLATFORM=xcb LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2 LANG=C.UTF-8
Xvfb "$DISPLAY" -screen 0 1280x720x24 -nolisten tcp -ac > "${XVFB_LOG:-/tmp/xvfb.log}" 2>&1 &
virtual=$!
trap 'kill "$virtual" 2>/dev/null || true' EXIT
for ((i = 0; i < 120; i++)); do
    [[ -S /tmp/.X11-unix/X77 ]] && break
    kill -0 "$virtual"
    sleep .1
done
[[ -S /tmp/.X11-unix/X77 ]]
"$@"
