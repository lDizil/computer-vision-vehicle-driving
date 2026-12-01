"""Replay controls over the pinned six-camera wire and emit evaluator-only evidence."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from carla_wire import CAMERA_NAMES, ControlReply
from reactive_occlusion_world import APPROACH_PROFILES, OcclusionWireWorld, run_occlusion_episode


SESSION = "occlusion.reference"
_HERE = Path(__file__).resolve().parent
_REFERENCE = _HERE / "reactive_occlusion_reference.py"
_EPISODES = (
    ("occluded-exit", "coast"),
    ("occluded-hold", "coast"),
    ("occluded-exit", "approach-yield-proceed"),
    ("occluded-hold", "approach-yield-proceed"),
    ("occluded-exit", "stop"),
    ("clear-exit", "coast"),
)


def worker_options(mode):
    # The child has only its reference control mode, not the branch or geometry.
    return dict(
        worker_argv=[sys.executable, "-B", "-u", str(_REFERENCE), mode],
        worker_cwd=str(_HERE), worker_env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        startup_budget_s=10., frame_budget_s=5.,
    )


def pair_pixel_check(approach, camera_profile):
    """Compare actual bytes at equal source-bound controls, including the first reveal."""
    worlds = tuple(OcclusionWireWorld(branch, session=SESSION, approach=approach, camera_profile=camera_profile)
                   for branch in ("occluded-exit", "occluded-hold"))
    prefix = []
    while all(world.termination is None for world in worlds):
        left, right = (world.observe() for world in worlds)
        if left.navigation != right.navigation:
            raise AssertionError("Paired navigation diverged")
        changed = tuple(name for name, a, b in zip(CAMERA_NAMES, left.bgra, right.bgra, strict=True) if a != b)
        base = dict(sim_us=left.stamp.sim_us, frame=left.stamp.frame, pose_xyz_rpy_ue=left.navigation.pose_xyz_rpy_ue,
                    motion_ue=left.navigation.motion_ue)
        am, bm = (world.metrics() for world in worlds)
        if changed:
            if am["first_observed_visible_us"] != left.stamp.sim_us or bm["first_observed_visible_us"] is not None:
                raise AssertionError("First differing capture is not the first observed exit")
            if changed != am["first_observed_visibility_cameras"]:
                raise AssertionError("A camera differs without seeing the exit")
            return dict(
                compare="byte-for-byte in all six BGRA cameras; exact NavFix", prefix=prefix,
                first_difference={
                    **base, "cameras": changed, "exit_wire_sha256": left.sha256, "hold_wire_sha256": right.sha256,
                    "exit_camera_sha256": _camera_sha(left), "hold_camera_sha256": _camera_sha(right),
                    "exit_first_visible_physics_us": am["first_visible_us"],
                    "exit_first_visible_physics_cameras": am["first_visibility_cameras"],
                },
            )
        if am["first_observed_visible_us"] is not None or bm["first_observed_visible_us"] is not None:
            raise AssertionError("An actor was observed inside the purported common hidden prefix")
        if left.sha256 != right.sha256:
            raise AssertionError("Equal payloads/stamps have different wire digests")
        prefix.append({**base, "wire_sha256": left.sha256, "camera_sha256": _camera_sha(left)})
        control = (0., 0., 1.) if left.stamp.frame == 0 else (0., 0., 0.)
        for world, packet in zip(worlds, (left, right), strict=True):
            world.apply_reply(packet, ControlReply(packet.stamp, packet.sha256, "candidate", control))
    raise AssertionError("Episode terminated before showing a visual difference")


def _camera_sha(packet):
    return {name: sha256(raw).hexdigest() for name, raw in zip(CAMERA_NAMES, packet.bgra, strict=True)}


def verify(approach, camera_profile):
    pair = pair_pixel_check(approach, camera_profile)
    episodes = tuple({
        "reference_control": mode,
        **run_occlusion_episode(branch, session=SESSION, approach=approach, camera_profile=camera_profile,
                                **worker_options(mode)),
    } for branch, mode in _EPISODES)
    result = dict(approach=approach, camera_profile=camera_profile, paired_capture=pair, episodes=episodes)
    stable = {**result, "episodes": [
        {**entry, "trace": [{k: v for k, v in row.items() if k != "exchange_wall_s"} for row in entry["trace"]]}
        for entry in episodes
    ]}
    result["replay_sha256"] = sha256(
        json.dumps(stable, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    ).hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approach", choices=APPROACH_PROFILES, default="long")
    parser.add_argument("--camera-profile", choices=("stock", "near_stereo"), default="near_stereo")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    import cv2
    cv2.setNumThreads(1)
    report = json.dumps(verify(args.approach, args.camera_profile), indent=2, allow_nan=False) + "\n"
    if args.output is None:
        sys.stdout.write(report)
    else:
        args.output.write_text(report)


if __name__ == "__main__":
    main()
