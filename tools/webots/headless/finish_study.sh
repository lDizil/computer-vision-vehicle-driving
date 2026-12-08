#!/usr/bin/env bash
set -euo pipefail
[[ $(uname -s) == Linux && $# == 5 && -z ${DISPLAY:-} ]] || {
    printf 'usage: %s <repo> <state> <supplements> <output> <queue-systemd-unit>\n' "$0" >&2
    exit 2
}
repo=$(realpath "$1")
state=$(realpath "$2")
supp=$(realpath "$3")
out=$(realpath -m "$4")
unit=$5
[[ $unit =~ ^mv-webots-study-[a-zA-Z0-9._-]+\.service$ ]] || exit 2
[[ ! -e $out ]] || exit 2
python=(/usr/bin/python3 -I -B)
while systemctl --user is-active --quiet "$unit"; do sleep 60; done
mkdir "$out"
systemctl --user show "$unit" --property=ActiveState,SubState,ExecMainStatus,Result > "$out/queue-state.txt" || true
scripts=$(dirname "$(realpath "$0")")
"${python[@]}" "$scripts/snapshot.py" --state "$state" --output "$out/final"
"${python[@]}" "$repo/scripts/webots/study.py" analyze --run "$out/final/runs/final" --output "$out/final/final-analysis"
MV_HEADLESS_ANALYSIS_REPO="$repo" "${python[@]}" "$scripts/model_effects.py" --evidence "$out/final" --output "$out/final/model-effect-proof"
mkdir "$out/final/timing"
cp "$supp/timing-raw/stride-1/comparison.json" "$out/final/timing/runtime-summary.json"
cp "$supp/timing-raw/stride-10/comparison.json" "$out/final/timing/stride10-diagnostic.json"
for d in qualification timing-raw official-plans independent-diagnostics reproduction; do cp -a "$supp/$d" "$out/$d"; done
cp "$out/queue-state.txt" "$out/reproduction/"
report_args=(--evidence "$out/final" --qualification-evidence "$out/qualification" --output "$out/view")
if [[ ${MV_PRIMARY_RERUN:-0} != 1 && -r $out/independent-diagnostics/darwin-webots-analysis/summary.json ]]; then
    report_args+=(--prior-darwin "$out/independent-diagnostics/darwin-webots-analysis/summary.json")
fi
"${python[@]}" "$scripts/render_report.py" "${report_args[@]}"
"${python[@]}" "$scripts/pack_report.py" --snapshot "$out" --output "$out/MV-Webots-Linux-results.zip"
sha256sum "$out/MV-Webots-Linux-results.zip" > "$out/archive.sha256"
