#!/usr/bin/env bash
set -euo pipefail
if [[ $(uname -s) != Linux || ${DISPLAY:-} != :77 || ! -S /tmp/.X11-unix/X77 || $# -ne 2 ]]; then
    printf 'usage: virtual-display.sh bash %s <input-rig> <empty-output>\n' "$0" >&2
    exit 2
fi
input=$(realpath "$1")
out=$(realpath "$2")
test -z "$(ls -A "$out")"
export MV_WEBOTS_REPO="$input/repo" MV_WEBOTS_ATTEMPT="$out" MV_WEBOTS_MODE=P MV_WEBOTS_SEED=0
export MV_WEBOTS_ROUTE_ID=calibration MV_WEBOTS_SCENARIO=calibration MV_WEBOTS_PROBE=calibration
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$out/project/worlds" "$out/home/tmp" "$out/home/config" "$out/home/cache"
export HOME="$out/home" TMPDIR="$out/home/tmp" XDG_CONFIG_HOME="$out/home/config" XDG_CACHE_HOME="$out/home/cache"
cp -r "$input/repo/scripts/webots/controllers" "$out/project/controllers"
for name in mv_driver mv_referee; do
    printf '\n[python]\nCOMMAND = /usr/bin/python3\n' >> "$out/project/controllers/$name/runtime.ini"
done
/usr/bin/python3 -B "$input/repo/scripts/webots/world.py" --proto-root "$input/protos" \
    --scenario calibration --seed 0 --output "$out/project/worlds/episode.wbt"
timeout -k 5s 100s /usr/local/webots/webots --batch --mode=fast --stdout --stderr --port=38125 "$out/project/worlds/episode.wbt"
/usr/bin/python3 -B "$input/repo/scripts/webots/smoke.py" "$out" --output "$out/calibration.json"
