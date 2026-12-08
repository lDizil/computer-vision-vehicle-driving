#!/usr/bin/env bash
set -euo pipefail
[[ $(uname -s) == Linux && -z ${DISPLAY:-} && $# -ge 3 && $# -le 4 ]] || exit 2
input=$(realpath "$1")
state=$(realpath "$2")
pace=$(realpath "$3")
stride=${4:-1}
[[ $stride == 1 || $stride == 10 ]] || exit 2
repo="$input/repo"
launcher=/repo/tools/webots/headless
profile="$input/model-profile.json"
execution="$state/execution.json"
output="$pace/stride-$stride"
mkdir "$output"
exec 9>"$state/.serial.lock"
flock 9
mapfile -t current < <(sudo nerdctl image inspect --format '{{.Id}}' mv-webots-headless:r2027a-rig mv-webots-headless:r2027a-model)
python3 - "$execution" "${current[@]}" <<'PY'
import json,sys
p=json.load(open(sys.argv[1])); assert [p['renderer_image_id'],p['model_image_id']]==sys.argv[2:]
PY

run_arm() (
    local mode=$1 bridge token evaluator cleanup
    bridge=$(mktemp -d "$output/bridge-$mode.XXXXXX")
    chmod 777 "$bridge"
    token="mv-pace-${bridge##*.}"
    evaluator="$token-clock"
    printf -v cleanup 'sudo nerdctl stop -t 3 %q %q >/dev/null 2>&1 || true; sudo nerdctl rm %q >/dev/null 2>&1 || true' \
        "$evaluator" "$token" "$token"
    trap "$cleanup" EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    sudo nerdctl run -d --name "$token" --platform linux/amd64 --network=none --cpus=4 --memory=8g --pids-limit=120 \
        --user 65534:65534 --read-only --cap-drop=ALL --security-opt no-new-privileges \
        --tmpfs /tmp:mode=1777,size=384m --volume "$repo:/repo:ro" --volume "$input/models:/models:ro" \
        --volume "$profile:/profile.json:ro" --volume "$bridge:/bridge:rw" --env HOME=/tmp \
        mv-webots-headless:r2027a-model /opt/mv-model/bin/python -I -B "$launcher/model_worker.py" \
        --manifest /profile.json --mode "$mode" --seed 0 --paced > "$bridge/model.id"
    for ((i=0;i<400;i++)); do
        [[ -s $bridge/ready.json && -S $bridge/frames.sock && -S $bridge/diagnostics.sock ]] && break
        sleep .1
    done
    if [[ ! -s $bridge/ready.json ]]; then
        sudo nerdctl logs "$token" > "$output/$mode.model-container.log" 2>&1 || true
        return 2
    fi
    rc=0
    sudo timeout -k 8s 230s nerdctl run --rm --name "$evaluator" --platform linux/amd64 --network=none --cpus=2 --memory=3g \
        --user "$(id -u):$(id -g)" --volume "$repo:/repo:ro" --volume "$pace/workload:/workload:ro" \
        --volume "$output:/output:rw" --volume "$bridge:/bridge:ro" --volume "$execution:/execution.json:ro" \
        mv-webots-headless:r2027a-rig /usr/bin/python3 -I -B "$launcher/pace_test.py" run \
        --workload /workload --output "/output/$mode" --mode "$mode" --seed 0 --frames 200 --warmup 20 --stride "$stride" || rc=$?
    sudo nerdctl logs "$token" > "$output/$mode.model-container.log" 2>&1 || true
    return "$rc"
)

run_arm A
run_arm D
python3 -I -B "$repo/tools/webots/headless/pace_test.py" compare --fast "$output/A" --hybrid "$output/D" --output "$output/comparison.json"
