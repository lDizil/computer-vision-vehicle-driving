"""Launch helper for the local scripted smoke only."""
import os
from pathlib import Path
import sys

import carla_wire

from reactive_wire_world import REAR_AXLE_IN_ACTOR_UE_M

_BENCH = Path(carla_wire.__file__).resolve().parent
_REPO = _BENCH.parent.parent
_SCRATCH = Path(__file__).resolve().parent


def fixture_options(name, session):
    argv = [
        sys.executable, "-B", "-u", str(_BENCH / "carla_live_worker.py"),
        "--factory", f"reactive_scripted_fixture:{name}",
        "--session", session,
        "--rear-axle-in-actor-ue-m", *map(str, REAR_AXLE_IN_ACTOR_UE_M),
        "--pinhole-verified", "--reply-budget-s", "3", "--slow-budget-s", "1",
        "--same-frame-wait-s", ".3", "--paused-simulator",
    ]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(map(str, (_REPO / "src", _BENCH, _SCRATCH))),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    return dict(session=session, worker_argv=argv, worker_env=env, worker_cwd=_SCRATCH,
                startup_budget_s=15., frame_budget_s=5.)
