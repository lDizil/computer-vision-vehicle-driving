#!/usr/bin/env bash
set -euo pipefail
[[ $(uname -s) == Linux && -z ${DISPLAY:-} && $# == 3 ]] || exit 2
input=$(realpath "$1")
state=$(realpath "$2")
extra=$(realpath "$3")
repo="$input/repo"
profile="$input/model-profile.json"
execution="$state/execution.json"
route=staggered-crossings
seed=0
frame=51
alternative=brake
root=/study/final
source="$root/episodes/$route/$seed/A/attempt-0001"
mkdir -p "$extra/results"
[[ -f "$state/final-stop-after-current" ]] || { printf 'Pause the matrix at an episode boundary before starting diagnostics.\n' >&2; exit 2; }
exec 9>"$state/.serial.lock"
flock 9
sim_ref=mv-webots-headless:r2027a-rig
model_ref=mv-webots-headless:r2027a-model
verify_images() {
    local -a current
    mapfile -t current < <(sudo nerdctl image inspect --format '{{.Id}}' "$sim_ref" "$model_ref")
    python3 - "$execution" "${current[@]}" <<'PY2'
import json,sys
p=json.load(open(sys.argv[1])); assert [p['renderer_image_id'],p['model_image_id']]==sys.argv[2:]
PY2
}
verify_images
sim=(--platform linux/amd64 --network=none --cpus=2 --memory=3g --shm-size=256m --user "$(id -u):$(id -g)"
     --env USER=webots --env HOME=/tmp --volume "$repo:/repo:ro" --volume "$input/protos:/protos:ro"
     --volume "$profile:/profile.json:ro" --volume "$execution:/execution.json:ro"
     --volume "$state/runs:/study:rw" --volume "$extra/results:/results:rw" --volume "$extra/fork_replay.py:/fork_replay.py:ro")
base=/repo/tools/webots/headless
sudo timeout -k 5s 45s nerdctl run --pull=never --rm "${sim[@]}" "$sim_ref" /usr/bin/python3 -I -B /fork_replay.py \
    freeze --study "$root" --source-attempt "$source" --frame "$frame" --alternative "$alternative" --output /results/window
printf '%s\n' 'post-hoc diagnostic selected in a recorded contact scene; a bank member, not an emitted Slow recommendation' > "$extra/results/selection.txt"

run_arm() (
    local role=$1 bridge token renderer cleanup status=0
    bridge=$(mktemp -d "$extra/results/bridge-$role.XXXXXX"); chmod 777 "$bridge"
    token="mv-fork-${bridge##*.}"; renderer="$token-eval"
    printf -v cleanup 'sudo nerdctl stop -t 3 %q %q >/dev/null 2>&1 || true; sudo nerdctl rm %q >/dev/null 2>&1 || true' \
      "$renderer" "$token" "$token"
    trap "$cleanup" EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    verify_images
    sudo nerdctl run --pull=never -d --name "$token" --platform linux/amd64 --network=none --cpus=4 --memory=8g --pids-limit=120 \
        --user 65534:65534 --read-only --cap-drop=ALL --security-opt no-new-privileges \
        --tmpfs /tmp:mode=1777,size=384m --volume "$repo:/repo:ro" --volume "$input/models:/models:ro" \
        --volume "$profile:/profile.json:ro" --volume "$bridge:/bridge:rw" --env HOME=/tmp \
        "$model_ref" /opt/mv-model/bin/python -I -B "$base/model_worker.py" --manifest /profile.json --mode A --seed "$seed" \
        > "$bridge/model.id"
    for ((i=0;i<400;i++)); do
        [[ -s $bridge/ready.json && -S $bridge/frames.sock && -S $bridge/diagnostics.sock ]] && break
        sleep .1
    done
    if [[ ! -s $bridge/ready.json ]]; then
        sudo nerdctl logs "$token" > "$extra/results/$role.model-container.log" 2>&1 || true
        return 2
    fi
    verify_images
    sudo timeout -k 8s 315s nerdctl run --pull=never --rm --name "$renderer" "${sim[@]}" --volume "$bridge:/bridge:ro" "$sim_ref" \
        bash "$base/virtual-display.sh" /usr/bin/python3 -I -B /fork_replay.py run-arm \
        --output /results/window --arm "$role" --wall-timeout-s 285 || status=$?
    sudo nerdctl logs "$token" > "$extra/results/$role.model-container.log" 2>&1 || true
    [[ $status == 0 || $status == 2 && -f $extra/results/window/$role/attempt.json ]]
)
run_arm fast
run_arm alternative
sudo timeout -k 5s 55s nerdctl run --pull=never --rm "${sim[@]}" "$sim_ref" /usr/bin/python3 -I -B /fork_replay.py pair --output /results/window
