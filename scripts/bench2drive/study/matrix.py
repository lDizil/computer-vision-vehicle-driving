"""Freeze and resume the official Bench2Drive 0.0.4 SENSORS route matrix."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

from preflight_carla_0915 import check_package
from study.route_results import logged_agent_deadline, read_evaluator


B2D_REVISION = "55831bf43c8097404157753afb21990a192c7a6d"
DEV10 = "drivetransformer_bench2drive_dev10.xml"
MATRIX = "bench2drive220.xml"
DATASET = "leaderboard/data"
CLOSED_LOOP_PROTOCOL_SHA256 = "d25d12912c475ad289b7530495688f1c2c04d1a57e1af5f2a85d0c649c506389"
EVALUATOR = "leaderboard/leaderboard/leaderboard_evaluator.py"
CARLA_BINARY = "CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping"
XML_PINS = {
    DEV10: "6dc398c3835578f026d6268c9a8db4bcabf2113a2f9a141611b66fe48bc68327",
    MATRIX: "ffff24b3a2b8584632730fb42de7cb6036af780c3952cfef08ee8cf96a712f88",
}
UPSTREAM_PINS = {
    EVALUATOR: "40f7404b97cd2570e1d4cee733a232787f366fb7763510286d04c114dceb8bbd",
    "leaderboard/leaderboard/utils/route_indexer.py": "031db4c0a67b05db85046fea589972373003460d7516459c2c97bd47bdfaf7e0",
    "leaderboard/leaderboard/utils/route_parser.py": "bfc68bc4c50a1724da19949c38ee27d049515fb08d051920d4c628a0ae643a93",
    "leaderboard/leaderboard/utils/statistics_manager.py": "7230cf3d612002402d1a31814402f22417f51ea6b83c7e94cadbf7b2f428a046",
    "scenario_runner/srunner/scenariomanager/carla_data_provider.py": "847de321323e1a7c4da5565cc31d1c7e46972408ad7f78b9068fd634ed45d425",
    "leaderboard/data/weather.xml": "14ed1c85ba5c8c9aa97e6b95ce0d9d85742310a9f13154690ec1f34577eb505b",
}
ROOT = Path(__file__).resolve().parents[3]
AGENT = ROOT / "scripts/bench2drive/mv_bench2drive_agent.py"
PROFILES = {"smoke": ((0,), ("A", "D")), "dev10": ((0,), tuple("ABCD")), "matrix": (tuple(range(5)), tuple("ABCD"))}
CONFLICT_TYPES = {
    "intersection": sorted((
        "BlockedIntersection", "CrossingBicycleFlow", "EnterActorFlow", "InterurbanActorFlow",
        "InterurbanAdvancedActorFlow", "InvadingTurn", "NonSignalizedJunctionLeftTurn",
        "NonSignalizedJunctionLeftTurnEnterFlow", "NonSignalizedJunctionRightTurn",
        "OppositeVehicleRunningRedLight", "OppositeVehicleTakingPriority", "PedestrianCrossing",
        "SignalizedJunctionLeftTurn", "SignalizedJunctionLeftTurnEnterFlow", "SignalizedJunctionRightTurn",
        "T_Junction", "VanillaNonSignalizedTurn", "VanillaNonSignalizedTurnEncounterStopsign",
        "VanillaSignalizedTurnEncounterGreenLight", "VanillaSignalizedTurnEncounterRedLight",
        "VehicleTurningRoute", "VehicleTurningRoutePedestrian",
    )),
    "lateral": sorted((
        "DynamicObjectCrossing", "HazardAtSideLane", "HazardAtSideLaneTwoWays", "HighwayCutIn", "HighwayExit",
        "MergerIntoSlowTraffic", "MergerIntoSlowTrafficV2", "ParkingCrossingPedestrian", "ParkingCutIn",
        "ParkingExit", "SequentialLaneChange", "StaticCutIn", "VehicleOpensDoorTwoWays",
    )),
}
REVIEW_CATEGORIES = ("host_failure", "driver_reset", "simulator_crash", "scheduler_preemption", "filesystem_failure", "startup_failure")
TERMINAL = {"completed", "agent_failure"}
RENDER_ENV = {
    "PATH", "HOME", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "VK_ICD_FILENAMES", "VK_DRIVER_FILES",
    "XDG_RUNTIME_DIR", "DISPLAY", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES",
    "__NV_PRIME_RENDER_OFFLOAD", "__GLX_VENDOR_LIBRARY_NAME",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _write_once(path, obj):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            json.dump(obj, handle, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink()


def _stamp():
    return datetime.now(timezone.utc).isoformat()


def _content(route):
    def semantic_text(text):
        return text if text and text.strip() else ""

    def structure(node, root=False):
        attributes = sorted((k, v) for k, v in node.attrib.items() if not (root and k == "id"))
        return node.tag, attributes, semantic_text(node.text), [
            (structure(child), semantic_text(child.tail)) for child in node
        ]

    return hashlib.sha256(json.dumps(structure(route, True), separators=(",", ":")).encode()).hexdigest()


def _read_routes(path, namesake):
    if path.stat().st_size > 1024 * 1024 or sha256(path) != XML_PINS[namesake]:
        raise ValueError(f"not the pinned 0.0.4 {namesake}: {path}")
    rows = {}
    for route in ET.parse(path).findall("./route"):
        key, town = route.get("id"), route.get("town")
        types = sorted({scenario.get("type", "") for scenario in route.findall("./scenarios/scenario")})
        if not key or not re.fullmatch(r"[0-9]+", key) or key in rows or not town or not types or "" in types:
            raise ValueError(f"invalid route in {namesake}")
        rows[key] = {"route_id": key, "town": town, "scenario_types": types, "content_sha256": _content(route)}
    return rows


def route_inventory(dev_xml, final_xml, tuning=None):
    dev, final = _read_routes(dev_xml, DEV10), _read_routes(final_xml, MATRIX)
    if (len(dev), len(final)) != (10, 220) or dev.get("3255", {}).get("town") != "Town13":
        raise ValueError("unexpected official route inventory")
    tuning = {} if tuning is None else tuning
    if not isinstance(tuning, dict) or any(key not in final or not isinstance(reason, str) or not reason.strip()
                                           for key, reason in tuning.items()):
        raise ValueError("tuning ledger must map official matrix route IDs to a reason")
    content_to_ids = defaultdict(list)
    for key, row in final.items():
        content_to_ids[row["content_sha256"]].append(key)
    exclusions = defaultdict(list)
    overlap = []
    for key, row in dev.items():
        by_content = content_to_ids[row["content_sha256"]]
        overlap.append({"dev_id": key, "by_id": key in final, "same_content_at_same_id": key in by_content,
                        "matrix_ids_by_content": by_content})
        for matched in sorted(set(by_content) | ({key} if key in final else set())):
            exclusions[matched].append(f"Dev10:{key}")
    for key, reason in sorted(tuning.items()):
        for matched in content_to_ids[final[key]["content_sha256"]]:
            exclusions[matched].append(f"Tuning:{key}: {reason}")
    kinds = set(CONFLICT_TYPES["intersection"]) | set(CONFLICT_TYPES["lateral"])
    if kinds - {kind for row in final.values() for kind in row["scenario_types"]}:
        raise ValueError("frozen conflict taxonomy has unknown scenario types")
    for key, row in final.items():
        row.update(conflict_slice=bool(kinds.intersection(row["scenario_types"])), tuning=key in exclusions)
    for row in dev.values():
        row.update(conflict_slice=bool(kinds.intersection(row["scenario_types"])), tuning=True)
    return {"routes": list(final.values()), "dev_routes": list(dev.values()), "dev10_overlap": overlap,
            "exclusion_reasons": dict(exclusions), "conflict_scenario_types": CONFLICT_TYPES}


def _git_revision(path, expected=None):
    def cmd(*args):
        return subprocess.check_output(("git", "--no-optional-locks", "-C", str(path), *args), text=True, timeout=30).strip()

    revision = cmd("rev-parse", "HEAD")
    if expected is not None and revision != expected:
        raise ValueError(f"unexpected checkout revision: {path}")
    if cmd("status", "--porcelain", "--untracked-files=normal"):
        raise ValueError(f"official runtime requires a clean checkout: {path}")
    return revision


def _absolute(value, kind="file"):
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"use an absolute {kind} path: {path}")
    resolved = path.resolve(strict=True)
    valid = path.is_dir() if kind == "directory" else path.is_file()
    if not valid or (kind == "executable" and not os.access(path, os.X_OK)):
        raise ValueError(f"missing {kind}: {path}")
    # Executing the symlink's target can bypass the evaluator's venv.
    return path if kind == "executable" else resolved


def _file_reference(spec):
    if not isinstance(spec, dict) or set(spec) != {"path", "sha256"}:
        raise ValueError("give each asset as {path, sha256}")
    path = _absolute(spec["path"])
    if sha256(path) != spec["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return {"path": str(path), "sha256": spec["sha256"]}


def _validate_smoke_receipt(path,*,model_manifest_sha256,calibration):
    receipt = _json(path)
    if (receipt.get('schema_version')!=1 or receipt.get('scope')!='official_recorder_post_run'
            or receipt.get('status')!='verified' or receipt.get('model_manifest_sha256')!=model_manifest_sha256
            or receipt.get('calibration')!=calibration):
        raise ValueError('Run the recorder verifier on the official smoke with the exact current calibration and model')
    _file_reference(receipt['manifest'])
    if (type(receipt.get("seed")) is not int or
            (receipt.get("route_id"), receipt.get("town"), receipt.get("track"), receipt["seed"]) != (
                "3255", "Town13", "SENSORS", 0)):
        raise ValueError("smoke receipt must describe route 3255 Town13 SENSORS at seed 0")
    records = receipt["records"]
    if set(records) != {"A", "D"}:
        raise ValueError("qualify both A and D through the official smoke route")
    assets = {}
    sources = set()
    for mode, record in records.items():
        count = record.get("consecutive_full_sensor_packets")
        checks = ("frame_binding_verified", "calibration_verified", "weights_loaded_verified",
                  "vehicle_state_feedback_verified", "next_observation_feedback_verified")
        if (type(count) is not int or count<12 or not all(record.get(key) is True for key in checks)
                or record.get('calibration_sha256')!=calibration['sha256']):
            raise ValueError(f"incomplete calibration, load, or 12-frame feedback evidence for smoke mode {mode}")
        refs = {name: _file_reference(record[name]) for name in ('evaluator','trace','recorder','worker_log','invocation')}
        if len({ref['path'] for ref in refs.values()}) != len(refs) or any(ref['path'] in sources for ref in refs.values()):
            raise ValueError('each smoke arm requires distinct evaluator, trace, recorder and worker files')
        sources.update(ref['path'] for ref in refs.values())
        result = read_evaluator(Path(refs['evaluator']['path']), '3255', 'Town13')
        if result.status not in TERMINAL or any(Path(ref['path']).stat().st_size == 0 for ref in refs.values()):
            raise ValueError(f'smoke mode {mode} did not produce terminal evaluator and feedback evidence')
        assets.update({f'smoke_{mode}_{name}':ref for name,ref in refs.items()})
    return assets


def _validate_dev10_receipt(path, routes):
    receipt = _json(path)
    review, revision = receipt.get("tuning_review"), receipt.get("dev10_project_revision")
    if (not isinstance(review, str) or not review.strip() or not isinstance(revision, str)
            or not re.fullmatch(r"[0-9a-f]{40}", revision)):
        raise ValueError("record the Dev10 revision and final tuning review")
    records = receipt["records"]
    if set(records) != set(routes) or any(set(by_mode) != set("ABCD") for by_mode in records.values()):
        raise ValueError("Dev10 receipt must cover all 10 IDs and four modes")
    assets = {}
    sources = set()
    for route_id, by_mode in records.items():
        for mode, reference in by_mode.items():
            evaluator = _file_reference(reference)
            if evaluator["path"] in sources:
                raise ValueError("each Dev10 arm requires its own raw evaluator file")
            sources.add(evaluator["path"])
            if read_evaluator(Path(evaluator["path"]), route_id, routes[route_id]["town"]).status not in TERMINAL:
                raise ValueError(f"missing terminal Dev10 result: {route_id}/{mode}")
            assets[f"dev10_{route_id}_{mode}_evaluator"] = evaluator
    return assets


def _evaluator_environment(carla, egg, b2d, declared_env):
    if not set(declared_env) <= RENDER_ENV or any(not isinstance(value, str) for value in declared_env.values()):
        raise ValueError("unexpected evaluator environment option")
    runner = b2d / "scenario_runner"
    return {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": str(Path.home()), **declared_env,
            "CARLA_ROOT": str(carla), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
            "SCENARIO_RUNNER_ROOT": str(runner),
            "PYTHONPATH": os.pathsep.join(map(str, (carla / "PythonAPI/carla", egg, b2d / "leaderboard",
                                                   runner, AGENT.parent)))}


def runtime_manifest(spec, profile):
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "amd64"):
        raise ValueError("official execution requires a Linux amd64 GPU host")
    if spec.get("dedicated_execution_isolation") is not True:
        raise ValueError("the pinned upstream cleanup requires a dedicated host or isolated PID namespace")
    b2d = _absolute(spec["b2d_root"], "directory")
    carla = _absolute(spec["carla_root"], "directory")
    evaluator = _absolute(spec["evaluator_python"], "executable")
    egg = _absolute(spec["carla_egg"])
    if check_package(carla) != "amd64_linux_elf_only" or not re.fullmatch(r"carla-0\.9\.15-py3\.[78]-linux-x86_64\.egg", egg.name):
        raise ValueError("expected official CARLA 0.9.15 Linux amd64 package and egg")
    _git_revision(b2d, B2D_REVISION)
    project_revision = _git_revision(ROOT)
    for name, digest in UPSTREAM_PINS.items():
        if sha256(b2d / name) != digest:
            raise ValueError(f"official upstream file drift: {name}")
    for name, digest in XML_PINS.items():
        if sha256(b2d / DATASET / name) != digest:
            raise ValueError(f"official XML drift: {name}")

    env = _evaluator_environment(carla, egg, b2d, spec.get("evaluator_env", {}))
    probe = ("import json,sys,carla,numpy,py_trees; "
             "from leaderboard.leaderboard_evaluator import LeaderboardEvaluator; "
             "print(json.dumps([sys.version, carla.__file__]))")
    python_version, imported_carla = json.loads(subprocess.check_output(
        (str(evaluator), "-c", probe), cwd=b2d, env=env, text=True, timeout=15).splitlines()[-1])
    abi = ".".join(python_version.split()[0].split(".")[:2])
    if abi not in ("3.7", "3.8") or f"-py{abi}-" not in egg.name:
        raise ValueError("unchanged evaluator and CARLA egg must share Python 3.7 or 3.8 ABI")
    if not Path(imported_carla).resolve().is_relative_to(egg):
        raise ValueError(f"evaluator imported CARLA from outside the pinned egg: {imported_carla}")
    mode_configs = spec["mode_configs"]
    if set(mode_configs) != set("ABCD"):
        raise ValueError("supply the four explicit A/B/C/D agent config files")
    pinned_configs = {}
    common = None
    for mode in "ABCD":
        path = _absolute(mode_configs[mode])
        config = _json(path)
        if "+" in str(path) or config.pop("study_mode", None) != mode:
            raise ValueError(f"agent config for {mode} must bind study_mode and have a plus-free path")
        if common is not None and common != config:
            raise ValueError("only study_mode may differ across A/B/C/D agent configs")
        common = config
        pinned_configs[mode] = {"path": str(path), "sha256": sha256(path)}
    if (_absolute(common["project_root"], "directory") != ROOT or common.get("pinhole_verified") is not True
            or common.get("planar_verified") is not True):
        raise ValueError("mode configs must share this MV checkout and measured pinhole and navigation calibration")
    _validate_study_wait(common)
    if common.get("observation_stride_ticks", 1) != 1:
        raise ValueError("official study requires every input callback; stride is diagnostic only")
    threshold = common.get("occlusion_threshold", .35)
    if threshold not in (.25, .35):
        raise ValueError("unrecognized Slow trigger threshold")
    _validate_actuator_profile(common)
    if (common.get("stereo_restart", False) or common.get("limit_slow_forward_effort", False)
            or common.get("slow_mode", "timed") != "timed" or common.get("camera_profile", "stock") != "stock"):
        raise ValueError("official modes use stock optics and timed interface without diagnostic policy overrides")

    launch = common["worker_launch"]
    launcher = _absolute(launch["launcher"], "executable")
    model_manifest = _absolute(launch["manifest"])
    model_profile = _json(model_manifest)
    if model_profile.get('mac_fast_component_mps') is True or model_profile.get('linux_cuda_dino') is True:
        raise ValueError('Unqualified accelerator diagnostics cannot qualify official runs')
    _validate_model_checkout(model_profile, project_revision)
    pins = {name: {"path": str(path), "sha256": sha256(path)} for name, path in {
        "agent": AGENT, "evaluator": b2d / EVALUATOR, "evaluator_python": evaluator, "carla_egg": egg,
        "carla_launcher": carla / "CarlaUE4.sh", "carla_binary": carla / CARLA_BINARY,
        "model_launcher": launcher, "model_manifest": model_manifest,
    }.items()}
    weights = {role: _file_reference(value) for role, value in spec["weights"].items()}
    if not {'fast_backbone','fast_head','road_head','bridge','slow_model','independent_detector'} <= weights.keys():
        raise ValueError('pin Fast backbone, both Fast heads, Bridge, Slow, and independent detector weights')
    assets = {name: _file_reference(value) for name, value in spec["qualification_evidence"].items()}
    required = {"carla_package_manifest", "additional_maps_manifest", "render_probe", "linux_model_load", "calibration", "transport"}
    if profile != "smoke":
        required.add("official_smoke")
    if profile == "matrix":
        required.add("official_dev10")
    if not required <= assets.keys():
        raise ValueError(f"missing qualification evidence: {sorted(required - assets.keys())}")
    calibration = _json(Path(assets["calibration"]["path"]))
    _validate_calibration_binding(common, calibration)
    assets.update(_validate_calibration_measurements(calibration))
    _verify_model_load(_json(Path(assets['linux_model_load']['path'])), weights, pins['model_manifest']['sha256'])
    if profile != "smoke":
        assets.update(_validate_smoke_receipt(Path(assets['official_smoke']['path']),
                         model_manifest_sha256=pins['model_manifest']['sha256'],calibration=assets['calibration']))
    if profile == "matrix":
        dev_routes = _read_routes(b2d / DATASET / DEV10, DEV10)
        assets.update(_validate_dev10_receipt(Path(assets["official_dev10"]["path"]), dev_routes))
    hardware, software = spec["hardware"], spec["software"]
    if (any(not isinstance(hardware.get(k),str) or not hardware[k].strip() for k in ('cpu','gpu','gpu_driver'))
            or any(type(hardware.get(k)) is not int or hardware[k]<=0 for k in ('gpu_vram_mib','ram_mib'))):
        raise ValueError("record CPU, GPU, driver, VRAM and RAM")
    if software.get("carla") != "0.9.15" or not software.get("model_environment"):
        raise ValueError("record CARLA 0.9.15 and the separate model environment")
    rpc, tm, rank = (spec.get("rpc_port", 2000), spec.get("traffic_manager_port", 8000), spec.get("gpu_rank", 0))
    if not all(type(port) is int and 1024 <= port <= 65535 for port in (rpc, tm)) or abs(rpc - tm) < 3:
        raise ValueError("use separated local nonprivileged CARLA and Traffic Manager ports")
    if type(rank) is not int or rank < 0:
        raise ValueError("invalid GPU rank")
    record = spec.get("record_carla", profile == "smoke")
    if type(record) is not bool or (profile == 'smoke' and not record):
        raise ValueError("the smoke profile requires the evaluator-side CARLA recorder")
    return {"status": "official_ready", "scope": "declared evidence + locally verified package, sources and weights",
            "host": {"system": platform.system(), "machine": platform.machine(), "release": platform.release()},
            "software": {**software, "bench2drive_revision": B2D_REVISION, "evaluator_python_abi": abi, "evaluator_python_version": python_version,
                         "project_revision": project_revision},
            "hardware": hardware, "b2d_root": str(b2d), "evaluator_env": env, "files": pins, "weights": weights,
            "evidence": assets, "mode_configs": pinned_configs, "rpc_port": rpc, "traffic_manager_port": tm,
            "gpu_rank": rank, "record_carla": record, "occlusion_threshold": threshold, "dedicated_execution_isolation": True}


def _validate_study_wait(config):
    from carla_wire import MAX_STUDY_WAIT_S

    wait, frame, slow = (config.get(key) for key in ("same_frame_wait_s", "frame_budget_s", "slow_budget_s"))
    if (config.get("synchronous_wait_verified") is not True
            or not all(type(v) in (int, float) and 0 < v <= 30 for v in (wait, frame, slow))
            or wait > min(MAX_STUDY_WAIT_S, frame, slow)):
        raise ValueError("route study requires a bounded same-frame wait within both budgets")


def _validate_actuator_profile(config):
    from carla_route_plan import calibrated_route_pace
    from carla_steering import SimulatorLongitudinalProfile, SimulatorSteeringProfile
    from carla_wire import LONGITUDINAL_PROFILE_FIELDS

    steering = config.get("steering_calibration")
    longitudinal = config.get("longitudinal_calibration")
    if (type(steering) is not list or len(steering) != 4 or "steering_max_command" not in config
            or type(longitudinal) is not dict or set(longitudinal) != LONGITUDINAL_PROFILE_FIELDS):
        raise ValueError("official routes require measured steering and longitudinal control profiles")
    turn = SimulatorSteeringProfile(*steering, max_command=config["steering_max_command"])
    effort = SimulatorLongitudinalProfile(**longitudinal)
    calibrated_route_pace(turn.max_speed_mps)
    if turn.min_speed_mps != 0. or turn.max_speed_mps > effort.speed_mps[-1]:
        raise ValueError("both actuator profiles must cover steering from rest through the stated speed range")


def _validate_calibration_binding(config, evidence):
    fields = ("rear_axle_in_actor_ue_m", "steering_calibration", "steering_max_command", "longitudinal_calibration")
    checks = ("stock_optics_verified", "independent_navigation_verified", "steering_range_reviewed",
              "longitudinal_range_reviewed", "launch_from_rest_verified", "synchronous_same_frame_wait_verified")
    if (evidence.get("scope") != "official_guard_review"
            or any(evidence.get("checks", {}).get(key) is not True for key in checks)
            or any(key not in evidence or evidence[key] != config.get(key) for key in fields)):
        raise ValueError("reviewed calibration must match the configured actuator and sensor parameters")


def _validate_calibration_measurements(review):
    from carla_wire import CAMERA_NAMES

    if (review.get("schema"), review.get("route_id"), review.get("town")) != (
            "mv-smoke-reviewed-calibration-v1", "3255", "Town13"):
        raise ValueError("reviewed calibration must identify the measured Town13 profile")
    if type(review.get("reviewer")) is not str or not review["reviewer"].strip():
        raise ValueError("name the calibration reviewer")
    declared = review.get("references", {})
    required = ("optics", "physics", "closed_loop", "closed_loop_protocol")
    if not set(required) <= declared.keys():
        raise ValueError("reviewed calibration requires optical, navigation and closed-loop evidence")
    raw = {name: _file_reference(declared[name]) for name in required}
    if raw["closed_loop_protocol"]["sha256"] != CLOSED_LOOP_PROTOCOL_SHA256:
        raise ValueError("closed-loop controller calibration used an unexpected test protocol")
    optics, physics, closed, protocol = (_json(Path(raw[name]["path"])) for name in required)
    cameras = optics.get("cameras", {})
    if (optics.get("result") != "observed_within_lab_tolerances" or optics.get("carla_versions") != ["0.9.15"]*2
            or set(cameras) != set(CAMERA_NAMES) or any(row.get("passed") is not True for row in cameras.values())):
        raise ValueError("all six stock cameras must pass the measured optics check")
    nav = physics.get("map_profile", {})
    conditions = ("all_cases_completed", "complete_calibration_samples", "sensor_agreement_in_sample",
                  "planar_assumption_agrees_in_sample")
    if (physics.get("client_server_versions") != ["0.9.15"]*2
            or physics.get("vehicle_blueprint") != "vehicle.lincoln.mkz_2020"
            or (nav.get("route_id"), nav.get("route_sha256")) != ("3255", XML_PINS[DEV10])
            or not physics.get("cases")
            or any(c.get("geometry", {}).get("gnss_mount_actor_m") != review["rear_axle_in_actor_ue_m"]
                   for c in physics["cases"])
            or any(physics.get("findings", {}).get(k) is not True for k in conditions)):
        raise ValueError("navigation must pass on the measured Town13 route and mounting")
    _validate_closed_loop_calibration(closed, protocol, review)
    return {f"calibration_{name}": reference for name, reference in raw.items()}


def _validate_closed_loop_calibration(summary, protocol, review):
    fields = ("rear_axle_in_actor_ue_m", "steering_calibration", "steering_max_command", "longitudinal_calibration")
    expected = {(case["name"], n): {stage["name"]: stage["ticks"] for stage in case["schedule"]}
                for case in protocol["cases"] for n in range(protocol["repeats"])}
    required = {"speed_ladder", "no_twitch_ramp", "left_1.5mps", "right_1.5mps", "left_3.4mps", "right_3.4mps"}
    cases = summary.get("cases", [])
    core_checks = {"sensor_speed", "fallback_rate"}
    stop_checks = core_checks | {"stop_s", "stop_distance_m", "remain_stopped"}
    speed_checks = core_checks | {"speed_mae", "speed_p95"}
    if (protocol.get("sim_dt_s") != .05 or protocol.get("repeats") != 2 or {k for k,_ in expected} != required
            or protocol.get("thresholds", {}).get("maximum_scored_phase_fallback_rate") != .02
            or summary.get("passed") is not True or summary.get("failure") is not None
            or summary.get("filter_ax") is not True or len(cases) != len(expected)
            or summary.get("configuration") != {key:review[key] for key in fields}):
        raise ValueError("closed-loop controller calibration did not pass the declared sensor-only test")
    measured = summary.get("controller", {}).get("code_sha256", {})
    if any(measured.get(name) != sha256(ROOT / f"scripts/bench2drive/{name}.py")
           for name in ("carla_adapter", "carla_steering", "carla_navfix")):
        raise ValueError("closed-loop controller code differs from the measured code")
    slots = set()
    for case in cases:
        key = case.get("case"), case.get("repeat")
        phases = {row["stage"]: row["frames"] for row in case["scores"]}
        if (key in slots or phases != expected.get(key) or len(case["scores"]) != len(phases)
                or case.get("passed") is not True or case.get("collisions") != []):
            raise ValueError("missing or failed closed-loop controller calibration case")
        for stage in case["scores"]:
            name, actual = stage["stage"], stage.get("checks", {})
            if name == "rest":
                continue
            if name == "stop":
                mandatory = stop_checks
            elif name == "turn":
                mandatory = speed_checks | {"curvature"}
            elif name.endswith("_ramp"):
                mandatory = core_checks | {"ramp_tracking_p95"}
            else:
                mandatory = speed_checks | {"time_to_target", "overshoot", "straight_heading"}
            if not mandatory <= actual.keys() or any(v is not True for v in actual.values()):
                raise ValueError("missing or failed closed-loop controller calibration case")
        slots.add(key)


def _validate_model_checkout(profile, revision):
    from .native_profile import PINNED_RUNTIME
    from native_worker_factory import FACTORY_PATH, PACE_PATH, WORKER_PATH

    if (profile.get("repository") != str(ROOT) or profile.get("repository_head") != revision
            or any(profile.get("repository_sources", {}).get(name) != sha256(ROOT/name)
                   for name in (WORKER_PATH, FACTORY_PATH, PACE_PATH, *PINNED_RUNTIME))):
        raise ValueError("the model manifest must pin the current study checkout and its controller sources")


def _verify_model_load(load, weights, manifest_sha256):
    verified = load.get('verified_model_assets',{})
    backbones = load.get('verified_alignment_backbones',{})
    actual = {
        'fast_backbone': backbones.get('vision',{}).get('files',{}).get('model.safetensors',{}).get('sha256'),
        'slow_model': backbones.get('language',{}).get('files',{}).get('model.safetensors',{}).get('sha256'),
        'fast_head': verified.get('cache/fast-metric-stage2-v1/trial/heads/fit/vision.safetensors'),
        'road_head': verified.get('cache/fast-ground-road-v1/trial/fit/fits/ground_history.safetensors'),
        'bridge': verified.get('cache/paired-slow-v1/fit/results/bridge-projector.safetensors'),
        'independent_detector': load.get('verified_sparse4d',{}).get('checkpoint_sha256'),
    }
    if (load.get('status') != 'worker_factory_loaded' or load.get('runtime',{}).get('system') != 'Linux'
            or load.get('launch_manifest_sha256') != manifest_sha256
            or any(role not in weights or weights[role]['sha256'] != sha for role,sha in actual.items())):
        raise ValueError('Linux model load must match the pinned launch profile and all six component weights')


def freeze(run_dir, profile, dev_xml, final_xml, tuning=None, runtime=None):
    inventory = route_inventory(dev_xml, final_xml, tuning)
    seeds, modes = PROFILES[profile]
    rows = inventory["routes"] if profile == "matrix" else inventory["dev_routes"]
    routes = [row for row in rows if profile != "smoke" or row["route_id"] == "3255"]
    qualification = {"status": "unqualified", "reason": "plan only; no Linux amd64 model/CARLA stand attested"}
    if runtime is not None:
        qualification = runtime_manifest(_json(runtime), profile)
        qualification["runtime_spec"] = {"path": str(runtime.resolve()), "sha256": sha256(runtime)}
    manifest = {
        "schema_version": 1, "scope": "official_bench2drive", "profile": profile, "created_utc": _stamp(),
        "bench2drive_revision": B2D_REVISION, "carla_version": "0.9.15", "track": "SENSORS", "mode_policy": _study_arm_policy(qualification.get("occlusion_threshold", .35)),
        "xml_sha256": XML_PINS, "upstream_source_sha256": UPSTREAM_PINS, "routes": routes, "seeds": list(seeds), "modes": list(modes),
        "planned_episodes": len(seeds) * len(modes) * len(routes), "qualification": qualification,
        "dev10_overlap": inventory["dev10_overlap"], "exclusion_reasons": inventory["exclusion_reasons"],
        "additional_tuning_ledger": tuning or {},
        "conflict_scenario_types": inventory["conflict_scenario_types"],
        "conflict_definition": "Explicit junction/topology scenarios or lateral crossing, cut-in, merging and side hazard; selected from the upstream descriptions without outcomes.",
        "seed_policy": "One fresh evaluator per episode; explicit Traffic Manager, Python hash and model-process RNG seeds. ScenarioRunner's provider keeps its fixed upstream seed 2000.",
        "resume_policy": "Skip terminal agent results; repeat only proven infrastructure failures with a new immutable attempt; never pass upstream --resume.",
        "success_rule": "Official Perfect/Completed at 100% route progress with no contact, route timeout or blocked vehicle.",
        "analysis_seed": 20261207, "bootstrap_samples": 10000,
        "secondary_family": {"pairs": ["B-A", "C-A", "D-C", "D-B"], "endpoints": ["independent_conflict_contact", "independent_success"], "adjustment": "Holm"},
        "thresholds": {"contact_ratio_upper": 0.75, "success_diff_lower_pp": -5, "slow_p95_ms": 300,
                       "slow_launch_max_share": 0.15, "fast_new_command_gap_p95_ms": 100},
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    with _lock(run_dir):
        if (run_dir / "episodes").exists():
            raise ValueError("cannot freeze into a run directory that already has episode data")
        path = run_dir / "manifest.json"
        _write_once(path, manifest)
        _write_once(run_dir / "manifest-integrity.json", {"manifest_sha256": sha256(path)})
    return manifest


@contextmanager
def _lock(run_dir):
    with (run_dir / ".matrix.lock").open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield handle


def _episodes(manifest):
    for row in manifest["routes"]:
        for seed in manifest["seeds"]:
            for mode in manifest["modes"]:
                yield row, seed, mode


def _recorder_hashes(config, attempt_dir):
    paths = sorted((attempt_dir / 'carla-recordings').glob('*.log')) if config['record_carla'] else []
    return {f'carla-recordings/{path.name}': _snapshot(path) for path in paths if path.is_file()}


def _identity(route_id, seed, mode, attempt):
    if not isinstance(route_id, str) or not re.fullmatch(r"[0-9]+", route_id):
        raise ValueError("invalid route ID")
    if (type(seed) is not int or seed not in range(5) or mode not in tuple("ABCD") or type(attempt) is not int
            or not 1 <= attempt <= 9999):
        raise ValueError("invalid episode identity")
    return {"schema_version": 1, "route_id": route_id, "seed": seed, "mode": mode, "attempt": attempt}


def _belongs(item, identity):
    return isinstance(item, dict) and all(type(item.get(k)) is type(v) and item[k] == v for k, v in identity.items())


def _episode(run_dir, route_id, seed, mode):
    _identity(route_id, seed, mode, 1)
    return run_dir / "episodes" / route_id / str(seed) / mode


def _attempts(episode):
    paths = sorted(path for path in episode.glob("attempt-*") if path.is_dir())
    if any(path.name != f"attempt-{index:04}" for index, path in enumerate(paths, 1)):
        raise ValueError(f"noncontiguous attempt IDs in {episode}")
    return paths



def _study_arm_policy(threshold=.35):
    from study.adaptive_trigger import parameters
    return {
        'A': {'fast':'shared','geometry_extra':False,'slow':False,'safety_veto':False},
        'B': {'fast':'shared','geometry_extra':True,'slow':False,'safety_veto':False},
        'C': {'fast':'shared','geometry_extra':False,'slow':True,'safety_veto':False},
        'D': {'fast':'shared','geometry_extra':False,'slow':True,'safety_veto':True},
        'common': {'routes':'stock six cameras, GNSS/IMU/speed, GPS plan only',
                   'wall_profile':'bounded same-frame lockstep; never qualifies continuous timing',
                   **parameters(),
                   'occlusion_threshold': threshold,
                   'trigger':f'Fast contact within 2.5s, unseen fraction > {threshold}, or recent brake advice against current throttle',
                   'overlap_rule':'Recheck a stable single rear overlap during straight braking within 250ms after no proposal; never suppress new entries.',
                   'visibility_rule':'First or new contact always eligible. In an unseen episode add early checks on a rising fraction or Fast brake-to-gas. No old command reuse.',
                   'braking_corridor':'0.3s reaction + v^2/(2*4m/s^2), sampled every 50ms along Fast lead',
                   'precision':'fresh frame + exact plan association + common kinematics and controller',
                   'slow_capacity':'one in flight, no queue, at least two admissible Fast candidates'},
    }


def _snapshot(path):
    return sha256(path) if path.is_file() else None


def _result(attempt, route_id, town=None):
    try:
        return read_evaluator(attempt / "evaluator.json", route_id, town)
    except ValueError:
        return None


def _assert_reviewable(attempt_dir, identity):
    path = attempt_dir / "attempt.json"
    if path.exists():
        item = _json(path)
        if not _belongs(item, identity) or item.get("status") != "incomplete":
            raise ValueError("only the same incomplete attempt can be declared technical")
    result = _result(attempt_dir, identity["route_id"])
    if result and result.status in TERMINAL:
        raise ValueError("a terminal evaluator outcome cannot be marked technical")
    if logged_agent_deadline(attempt_dir / "evaluator.log"):
        raise ValueError("the evaluator reports an agent command deadline; preserve it for review")
    try:
        partial = _json(attempt_dir / "evaluator.json")["_checkpoint"]["records"]
    except (OSError, KeyError, TypeError, ValueError):
        partial = []
    for row in partial if isinstance(partial, list) else []:
        if not isinstance(row, dict) or row.get("route_id") != f"RouteScenario_{identity['route_id']}_rep0":
            continue
        infractions = row.get("infractions", {})
        raw_status = row.get("status", "")
        agent_status = raw_status in ("Perfect", "Completed", "Failed") or (
            isinstance(raw_status, str) and raw_status.startswith("Failed - ") and raw_status != "Failed - Simulation crashed"
        )
        if (isinstance(infractions, dict) and any(infractions.get(key) for key in (
                "collisions_layout", "collisions_pedestrian", "collisions_vehicle", "route_timeout", "scenario_timeouts",
                "vehicle_blocked", "route_dev",
        ))) or agent_status:
            raise ValueError("a partial checkpoint already records an agent outcome; preserve it for review")


def verify_technical_verdict(attempt_dir, route_id, seed, mode, attempt):
    identity = _identity(route_id, seed, mode, attempt)
    item = _json(attempt_dir / "technical-verdict.json")
    _assert_reviewable(attempt_dir, identity)
    if (not _belongs(item, identity) or item.get("status") != "technical_failure"
            or item.get("category") not in REVIEW_CATEGORIES
            or any(not isinstance(item.get(k), str) or not item[k].strip() for k in ("reviewer", "reason"))):
        raise ValueError("invalid technical verdict")
    raw_files = {"evaluator_sha256": "evaluator.json", "attempt_sha256": "attempt.json", "evaluator_log_sha256": "evaluator.log"}
    if any(item.get(digest_key) != _snapshot(attempt_dir / name) for digest_key, name in raw_files.items()):
        raise ValueError("technical verdict no longer matches the original attempt")
    evidence = item.get("evidence")
    if (not isinstance(evidence, dict) or evidence.get("path") != "technical-evidence"
            or not isinstance(evidence.get("sha256"), str)
            or sha256(attempt_dir / "technical-evidence") != evidence["sha256"]):
        raise ValueError("technical verdict evidence missing or changed")
    return item


def review_technical(run_dir, route_id, seed, mode, attempt, category, reason, reviewer, evidence):
    if not reviewer.strip() or not reason.strip() or category not in REVIEW_CATEGORIES:
        raise ValueError("record an infrastructure category, concrete reason and reviewer")
    if not 0 < evidence.stat().st_size <= 16 * 1024 * 1024:
        raise ValueError("provide a bounded nonempty infrastructure evidence file")
    with _lock(run_dir):
        manifest_path = run_dir / "manifest.json"
        manifest = _json(manifest_path)
        if manifest.get("scope") == "official_bench2drive":
            _check_manifest_integrity(manifest_path)
        if not any((row["route_id"], s, m) == (route_id, seed, mode) for row, s, m in _episodes(manifest)):
            raise ValueError("attempt does not belong to this manifest")
        attempt_dir = _episode(run_dir, route_id, seed, mode) / f"attempt-{attempt:04}"
        identity = _identity(route_id, seed, mode, attempt)
        if not attempt_dir.is_dir():
            raise ValueError("the attempt has not been started")
        _assert_reviewable(attempt_dir, identity)
        copied = attempt_dir / "technical-evidence"
        with evidence.open("rb") as reader, copied.open("xb") as writer:
            shutil.copyfileobj(reader, writer)
        _write_once(attempt_dir / "technical-verdict.json", {
            **identity, "status": "technical_failure", "category": category, "reason": reason,
            "reviewer": reviewer, "reviewed_utc": _stamp(), "evidence": {"path": copied.name, "sha256": sha256(copied)},
            "evaluator_sha256": _snapshot(attempt_dir / "evaluator.json"), "attempt_sha256": _snapshot(attempt_dir / "attempt.json"),
            "evaluator_log_sha256": _snapshot(attempt_dir / "evaluator.log"),
        })


def _retryable(attempt_dir, route_id, seed, mode, attempt):
    result = _result(attempt_dir, route_id)
    if result and result.status in TERMINAL:
        return False
    path = attempt_dir / "attempt.json"
    if path.exists():
        item = _json(path)
        if (_belongs(item, _identity(route_id, seed, mode, attempt)) and item.get("status") == "technical_failure"
                and item.get("failure_stage") == "spawn"
                and item.get("exit_code") is None and not (attempt_dir / "evaluator.json").exists()
                and (attempt_dir / "start.json").is_file()):
            return True
    if (attempt_dir / "technical-verdict.json").exists():
        verify_technical_verdict(attempt_dir, route_id, seed, mode, attempt)
        return True
    return False


def _terminal_checkpoint(attempt_dir, row, seed, mode, attempt):
    result = _result(attempt_dir, row["route_id"], row["town"])
    metadata_file = attempt_dir / "attempt.json"
    if result is None or result.status not in TERMINAL or not metadata_file.is_file():
        return False
    metadata = _json(metadata_file)
    return (_belongs(metadata, _identity(row["route_id"], seed, mode, attempt))
            and metadata.get("status") == result.status
            and metadata.get("evaluator_sha256") == sha256(attempt_dir / "evaluator.json"))


def _command(config, profile, route_id, seed, mode, attempt_dir):
    b2d = Path(config["b2d_root"])
    args = [config["files"]["evaluator_python"]["path"], str(b2d / EVALUATOR), "--host", "127.0.0.1",
            "--port", str(config["rpc_port"]), "--traffic-manager-port", str(config["traffic_manager_port"]),
            "--traffic-manager-seed", str(seed), "--gpu-rank", str(config["gpu_rank"]),
            "--routes", str(b2d / DATASET / (MATRIX if profile == "matrix" else DEV10)),
            "--routes-subset", route_id, "--repetitions", "1", "--track", "SENSORS",
            "--agent", config["files"]["agent"]["path"], "--agent-config", config["mode_configs"][mode]["path"],
            "--checkpoint", str(attempt_dir / "evaluator.json"), "--debug-checkpoint", str(attempt_dir / "live-results.txt")]
    if config["record_carla"]:
        if not re.fullmatch(r"[A-Za-z0-9._/-]+", str(attempt_dir)):
            raise ValueError("CARLA recorder requires an ASCII path without spaces and +")
        args.extend(("--record", str(attempt_dir / "carla-recordings")))
    return args


def _launch(config, profile, row, seed, mode, attempt_dir, attempt, *, lock_fds=()):
    identity = _identity(row["route_id"], seed, mode, attempt)
    command = _command(config, profile, row["route_id"], seed, mode, attempt_dir)
    attempt_dir.mkdir(parents=True)
    if config["record_carla"]:
        (attempt_dir / "carla-recordings").mkdir()
    env = {**config["evaluator_env"], "PYTHONHASHSEED": str(seed), "MV_STUDY_EPISODE_SEED": str(seed),
           "MV_STUDY_TRACE": str(attempt_dir / "trace.jsonl")}
    started = _stamp()
    _write_once(attempt_dir / "start.json", {**identity, "command": command, "started_utc": started})
    code = None
    failure_stage = None
    route_status = None
    with (attempt_dir / "evaluator.log").open("xb") as log:
        try:
            code = subprocess.run(command, cwd=config["b2d_root"], env=env, stdout=log,
                                  stderr=subprocess.STDOUT, pass_fds=lock_fds).returncode
        except OSError as exc:
            status, reason, failure_stage = "technical_failure", str(exc), "spawn"
        else:
            result = _result(attempt_dir, row["route_id"], row["town"])
            status = result.status if result and result.status in TERMINAL else "incomplete"
            reason = result.reason if result else "missing, malformed or nonterminal evaluator record"
            route_status = result.route_status if result else None
    _record_attempt(config, attempt_dir, identity, status=status, code=code, reason=reason,
                    route_status=route_status, failure_stage=failure_stage)
    return status


def _record_attempt(config, attempt_dir, identity, *, status, code, reason, route_status,
                    failure_stage=None, recovery_digest=None):
    digests = {name: digest for name in ("start.json", "trace.jsonl", "worker.log", "evaluator.log")
               if (digest := _snapshot(attempt_dir / name))}
    digests.update(_recorder_hashes(config, attempt_dir))
    digest = _snapshot(attempt_dir / "evaluator.json")
    if recovery_digest is not None and digest != recovery_digest:
        raise ValueError("evaluator checkpoint changed during recovery")
    time_field = "recovered_utc" if recovery_digest is not None else "finished_utc"
    _write_once(attempt_dir / "attempt.json", {**identity, "status": status, "exit_code": code, "reason": reason,
                "evaluator_record_status": route_status, "failure_stage": failure_stage, time_field: _stamp(),
                "evaluator_sha256": digest, "artifact_sha256": digests})


def recover_terminal(run_dir, route_id, seed, mode, attempt):
    identity = _identity(route_id, seed, mode, attempt)
    with _lock(run_dir):
        manifest_path = run_dir / "manifest.json"
        _check_manifest_integrity(manifest_path)
        manifest = _json(manifest_path)
        config = manifest["qualification"]
        if manifest["scope"] != "official_bench2drive" or config["status"] != "official_ready":
            raise ValueError("recovery requires a frozen qualified official run")
        row = next((r for r, s, m in _episodes(manifest) if (r["route_id"], s, m) == (route_id, seed, mode)), None)
        if row is None:
            raise ValueError("episode is outside the frozen manifest")
        existing = _attempts(_episode(run_dir, route_id, seed, mode))
        if not existing or len(existing) != attempt or any(
            not _retryable(path, route_id, seed, mode, n) for n, path in enumerate(existing[:-1], 1)
        ):
            raise ValueError("recover only the latest attempt with no prior unresolved or terminal attempt")
        target = existing[-1]
        if target.is_symlink() or any((target / name).exists() for name in ("attempt.json", "technical-verdict.json")):
            raise ValueError("recovery cannot replace attempt or review metadata")
        start = _json(target / "start.json")
        if (not _belongs(start, identity)
                or start.get("command") != _command(config, manifest["profile"], route_id, seed, mode, target)
                or not (target / "evaluator.log").is_file()):
            raise ValueError("original evaluator invocation does not match the frozen episode")
        sealed = sha256(target / "evaluator.json")
        outcome = read_evaluator(target / "evaluator.json", route_id, row["town"])
        if outcome.status not in TERMINAL:
            raise ValueError("cannot recover a nonterminal or technical checkpoint")
        _record_attempt(config, target, identity, status=outcome.status, code=None, reason=outcome.reason,
                        route_status=outcome.route_status, recovery_digest=sealed)
    return {"status": outcome.status, "recovered": True, **identity}


def _run_plan(run_dir, manifest, config, limit=None, retry_technical=False, max_attempts=2, *, lock_fds=()):
    started, last, skipped_terminal, skipped_unresolved = 0, None, 0, 0
    for row, seed, mode in _episodes(manifest):
        if limit is not None and started >= limit:
            break
        episode = _episode(run_dir, row["route_id"], seed, mode)
        previous = _attempts(episode)
        if previous:
            earlier = tuple(enumerate(previous[:-1], 1))
            if _terminal_checkpoint(previous[-1], row, seed, mode, len(previous)) and all(
                _retryable(path, row["route_id"], seed, mode, number) for number, path in earlier
            ):
                skipped_terminal += 1
                continue
            if not retry_technical or len(previous) >= max_attempts or not all(
                _retryable(path, row["route_id"], seed, mode, number) for number, path in enumerate(previous, 1)
            ):
                skipped_unresolved += 1
                continue
        number = len(previous) + 1
        last = _launch(config, manifest["profile"], row, seed, mode,
                       episode / f"attempt-{number:04}", number, lock_fds=lock_fds)
        started += 1
        if last not in TERMINAL:
            break
    return {"attempts_started": started, "last_status": last, "skipped_terminal": skipped_terminal,
            "skipped_unresolved": skipped_unresolved}


def _check_manifest_integrity(path):
    if _json(path.with_name("manifest-integrity.json")) != {"manifest_sha256": sha256(path)}:
        raise ValueError("run manifest changed since freeze")


def _official_run(run_dir, limit, retry_technical, max_attempts):
    with _lock(run_dir) as run_lock:
        path = run_dir / "manifest.json"
        _check_manifest_integrity(path)
        manifest = _json(path)
        config = manifest["qualification"]
        if manifest["scope"] != "official_bench2drive" or config["status"] != "official_ready":
            raise ValueError("planning manifests cannot launch the evaluator; freeze a qualified official run")
        runtime = config["runtime_spec"]
        canonical = runtime_manifest(_json(Path(_file_reference(runtime)["path"])), manifest["profile"])
        if {**canonical, "runtime_spec": runtime} != config:
            raise ValueError("runtime drift since freeze")
        b2d = Path(config["b2d_root"])
        inventory = route_inventory(b2d / DATASET / DEV10, b2d / DATASET / MATRIX, manifest["additional_tuning_ledger"])
        rows = inventory["routes"] if manifest["profile"] == "matrix" else inventory["dev_routes"]
        expected = [row for row in rows if manifest["profile"] != "smoke" or row["route_id"] == "3255"]
        seeds, modes = map(list, PROFILES[manifest["profile"]])
        if (manifest["seeds"] != seeds or manifest["modes"] != modes or manifest["routes"] != expected
                or manifest.get('mode_policy') != _study_arm_policy(config['occlusion_threshold'])):
            raise ValueError("manifest differs from the frozen official route matrix")
        carla_root = Path(config["evaluator_env"]["CARLA_ROOT"])
        with (carla_root / "CarlaUE4.sh").open("rb") as launcher:
            fcntl.flock(launcher, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # The evaluator itself keeps both locks if this runner dies after spawning it.
            return _run_plan(run_dir, manifest, config, limit, retry_technical, max_attempts,
                             lock_fds=(run_lock.fileno(), launcher.fileno()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    subs = parser.add_subparsers(dest="action", required=True)
    plan = subs.add_parser("freeze", help="make an immutable run manifest before looking at outcomes")
    plan.add_argument("--profile", choices=PROFILES, required=True)
    plan.add_argument("--dev10-xml", type=Path, required=True)
    plan.add_argument("--matrix-xml", type=Path, required=True)
    plan.add_argument("--tuning-ledger", type=Path, help="JSON mapping any additional tuning route IDs to their provenance")
    plan.add_argument("--runtime", type=Path, help="qualified Linux runtime specification; omit for planning")
    run = subs.add_parser("run", help="execute or resume episodes without overwriting prior attempts")
    run.add_argument("--limit", type=int, help="max new attempts this invocation")
    run.add_argument("--retry-technical", action="store_true", help="allow retry of proven infrastructure failures")
    run.add_argument("--max-attempts", type=int, default=2)
    review = subs.add_parser("review-technical", help="record independently verified infrastructure failure evidence")
    review.add_argument("--route-id", required=True)
    review.add_argument("--seed", required=True, type=int)
    review.add_argument("--mode", choices=tuple("ABCD"), required=True)
    review.add_argument("--attempt", required=True, type=int)
    review.add_argument("--category", required=True, choices=REVIEW_CATEGORIES)
    review.add_argument("--reviewer", required=True)
    review.add_argument("--reason", required=True)
    review.add_argument("--evidence", required=True, type=Path)
    recover = subs.add_parser("recover-terminal", help="seal an existing terminal checkpoint without rerunning")
    recover.add_argument("--route-id", required=True)
    recover.add_argument("--seed", required=True, type=int)
    recover.add_argument("--mode", choices=tuple("ABCD"), required=True)
    recover.add_argument("--attempt", required=True, type=int)
    recover.add_argument("--evaluator-stopped", action="store_true", required=True,
                         help="explicitly confirm that the original evaluator and its subprocesses are stopped")
    for sub in (plan, run, review, recover):
        sub.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    run_dir = args.run_dir.resolve()
    try:
        if args.action == "freeze":
            ledger = _json(args.tuning_ledger) if args.tuning_ledger else None
            manifest = freeze(run_dir, args.profile, args.dev10_xml, args.matrix_xml, ledger, args.runtime)
            result = {"manifest": str(run_dir / "manifest.json"), "planned_episodes": manifest["planned_episodes"],
                      "qualification": manifest["qualification"]["status"]}
        elif args.action == "run":
            if (args.limit is not None and args.limit < 1) or not 1 <= args.max_attempts <= 9999:
                raise ValueError("positive run limit and 1..9999 total attempts required")
            result = _official_run(run_dir, args.limit, args.retry_technical, args.max_attempts)
        elif args.action == "recover-terminal":
            result = recover_terminal(run_dir, args.route_id, args.seed, args.mode, args.attempt)
        else:
            review_technical(run_dir, args.route_id, args.seed, args.mode, args.attempt, args.category, args.reason,
                             args.reviewer, args.evidence)
            result = {"status": "technical_verdict_saved"}
    except (OSError, ValueError, KeyError, IndexError, TypeError, ET.ParseError, subprocess.SubprocessError) as exc:
        print(f"matrix: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 2 if result.get("last_status") in {"incomplete", "technical_failure"} or result.get("skipped_unresolved") else 0


if __name__ == "__main__":
    sys.exit(main())
