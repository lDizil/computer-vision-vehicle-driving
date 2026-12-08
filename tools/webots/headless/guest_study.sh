#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'usage: %s <input-dir> <state-dir> {configure|freeze <profile>|run <run-name> <route> <seed> <mode>|analyze <run-name>}\n' "$0" >&2
    exit 2
}
[[ $(uname -s) == Linux && $# -ge 3 && -z ${DISPLAY:-} ]] || usage
input=$(realpath "$1")
state=$(realpath "$2")
shift 2
repo="$input/repo"
profile="$input/model-profile.json"
execution="$state/execution.json"
sim_image=mv-webots-headless:r2027a-rig
model_image=mv-webots-headless:r2027a-model
revision=$(<"$input/revision.txt")
launcher=/repo/tools/webots/headless
sim=(--platform linux/amd64 --network=none --cpus=2 --memory=3g --shm-size=256m
    --env USER=webots --env HOME=/tmp --volume "$repo:/repo:ro" --volume "$input/protos:/protos:ro")
model=(--platform linux/amd64 --network=none --cpus=4 --memory=8g --pids-limit=120 --user 65534:65534
    --read-only --cap-drop=ALL --security-opt no-new-privileges --tmpfs /tmp:mode=1777,size=384m
    --volume "$repo:/repo:ro" --volume "$input/models:/models:ro" --env HOME=/tmp)
mkdir -p "$state/runs"
exec 9>"$state/.serial.lock"
flock -n 9 || { printf 'A study process is already running.\n' >&2; exit 2; }

image_ids() {
    sudo nerdctl image inspect --format '{{.Id}}' "$sim_image" "$model_image"
}

verify_execution() {
    [[ -s $profile && -s $execution ]] || { printf 'Run configure before freezing or driving.\n' >&2; exit 2; }
    mapfile -t current < <(image_ids)
    python3 - "$execution" "${current[@]}" "$revision" <<'PY'
import json,sys
p=json.load(open(sys.argv[1])); assert [p['renderer_image_id'],p['model_image_id'],p['source_revision']]==sys.argv[2:]
PY
}

configure() {
    [[ ! -e $profile && ! -e $execution ]] || { printf 'Configuration already exists; choose new dirs for a new environment.\n' >&2; exit 2; }
    local profile_temp status_temp
    profile_temp=$(mktemp "$input/.profile.XXXXXX")
    status_temp=$(mktemp "$state/.execution.XXXXXX")
    sudo timeout -k 3s 30s nerdctl run --rm "${model[@]}" \
        --env PYTHONPATH=/repo/scripts/bench2drive:/repo/src "$model_image" /bin/sh -ec '
        /opt/mv-model/bin/python -B -m study.native_profile --repo /repo --models /models \
          --output /dev/shm/profile.json --revision "$1" --python-read-root /opt/mv-python --linux-candidate
        exec sed -n "1,150p" /dev/shm/profile.json
    ' sh "$revision" > "$profile_temp"
    chmod 444 "$profile_temp"
    ln "$profile_temp" "$profile"
    rm -f "$profile_temp"
    mapfile -t current < <(image_ids)
    local renderer
    renderer=$(sudo timeout -k 3s 30s nerdctl run --rm "${sim[@]}" "$sim_image" \
        bash "$launcher/virtual-display.sh" glxinfo -B | awk -F ': ' '/OpenGL renderer string/ {print $2}')
    [[ $renderer == llvmpipe* ]] || { printf 'Unexpected Linux renderer: %s\n' "$renderer" >&2; exit 2; }
    python3 - "${current[@]}" "$renderer" "$revision" > "$status_temp" <<'PY'
import json,platform,sys
renderer_image,model_image,renderer,revision=sys.argv[1:]
assert renderer_image.startswith('sha256:') and model_image.startswith('sha256:')
print(json.dumps({'scope':'webots_local_linux','source_revision':revision,
 'renderer':'xvfb-mesa-llvmpipe','renderer_provenance':renderer,'display':':77','network':'none',
 'renderer_image_id':renderer_image,'model_image_id':model_image,'guest_machine':platform.machine(),
 'execution_architecture':'linux/amd64','guest_kernel':platform.release(),
 'cpu_limits':{'renderer':2,'model':4},'memory_limits_gib':{'renderer':3,'model':8},
 'model_isolation':'independent OCI networkless, read-only, empty capability bounding set, no-new-privileges, seccomp, private tmpfs; no results mount'},indent=2,sort_keys=True))
PY
    chmod 444 "$status_temp"
    ln "$status_temp" "$execution"
    rm -f "$status_temp"
    sudo timeout -k 5s 110s nerdctl run --rm "${model[@]}" --volume "$profile:/profile.json:ro" "$model_image" \
        /opt/mv-model/bin/python -I -B "$launcher/model_worker.py" --manifest /profile.json --preflight \
        > "$state/model-preflight.json" 2> "$state/model-preflight.log"
    chmod a+r "$state/model-preflight.json" "$state/model-preflight.log"
}

freeze() {
    verify_execution
    local kind=$1 inventory=holdout-routes.json
    if [[ $kind == qualification-ad ]]; then inventory=qualification-routes.json; fi
    sudo timeout -k 3s 30s nerdctl run --rm "${sim[@]}" --user "$(id -u):$(id -g)" --volume "$state/runs:/study:rw" \
        --volume "$input/models:/models:ro" --volume "$profile:/profile.json:ro" \
        --volume "$execution:/execution.json:ro" "$sim_image" \
        /usr/bin/python3 -I -B "$launcher/freeze_study.py" --profile "$kind" --run "/study/$kind" --inventory "$launcher/$inventory" --timeout 720
}

run() (
    verify_execution
    local kind=$1 route=$2 seed=$3 mode=$4 bridge token renderer model_log
    [[ $kind =~ ^(qualification-ad|dev|final)$ && $route =~ ^[a-z][a-z0-9-]{0,47}$ && $seed =~ ^[0-9]{1,6}$ && $mode =~ ^[ABCD]$ ]] || usage
    grep -q 'worker_factory_loaded' "$state/model-preflight.json"
    bridge=$(mktemp -d "$state/bridge.XXXXXX")
    chmod 777 "$bridge"
    token="mv-study-${bridge##*.}"
    renderer="${token}-eval"
    model_log="$state/$kind-$route-$seed-$mode-${bridge##*.}.model-container.log"
    (set -o noclobber; : > "$model_log")
    local cleanup
    printf -v cleanup 'sudo nerdctl stop -t 3 %q %q >/dev/null 2>&1 || true; sudo nerdctl rm %q >/dev/null 2>&1 || true' \
        "$renderer" "$token" "$token"
    trap "$cleanup" EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    sudo nerdctl run -d --name "$token" "${model[@]}" --volume "$profile:/profile.json:ro" \
        --volume "$bridge:/bridge:rw" "$model_image" /opt/mv-model/bin/python -I -B "$launcher/model_worker.py" \
        --manifest /profile.json --seed "$seed" --mode "$mode" > "$bridge/model.id"
    for ((i=0;i<400;i++)); do
        [[ -s $bridge/ready.json && -S $bridge/frames.sock && -S $bridge/diagnostics.sock ]] && break
        sleep .1
    done
    if [[ ! -s $bridge/ready.json ]]; then
        sudo nerdctl logs "$token" > "$model_log" 2>&1 || true
        printf 'The model socket was not ready before Webots started.\n' >&2
        return 2
    fi
    local result=0
    sudo timeout -k 12s 790s nerdctl run --rm --name "$renderer" "${sim[@]}" --user "$(id -u):$(id -g)" \
        --volume "$state/runs:/study:rw" --volume "$profile:/profile.json:ro" --volume "$execution:/execution.json:ro" \
        --volume "$bridge:/bridge:ro" --env MV_OCI_MODEL=1 "$sim_image" \
        bash "$launcher/virtual-display.sh" /usr/bin/python3 -I -B "$launcher/episode.py" --run "/study/$kind" \
            --route "$route" --seed "$seed" --mode "$mode" || result=$?
    sudo nerdctl logs "$token" > "$model_log" 2>&1 || true
    if [[ $result == 0 ]] && ! sudo test -s "$state/runs/$kind/episodes/$route/$seed/$mode/attempt-0001/trace.jsonl"; then
        printf 'The simulator did not produce a driver trace. Keep the receipt and stop before the next arm.\n' >&2
        result=2
    fi
    return "$result"
)

analyze() {
    local kind=$1
    [[ $kind =~ ^(qualification-ad|dev|final)$ ]] || usage
    sudo timeout -k 5s 150s nerdctl run --rm "${sim[@]}" --user "${ANALYSIS_UID:-$(id -u)}:$(id -g)" \
        --volume "$state/runs:/study:ro" --volume "$state:/results:rw" "$sim_image" \
        /usr/bin/python3 -I -B /repo/scripts/webots/study.py analyze --run "/study/$kind" --output "/results/$kind-analysis"
}

case $1:$# in
    configure:1) configure ;;
    freeze:2) freeze "$2" ;;
    run:5) run "$2" "$3" "$4" "$5" ;;
    analyze:2) analyze "$2" ;;
    *) usage ;;
esac
