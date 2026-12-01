"""Write a reproducible local receipt using only the typed scripted backend."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from reactive_fixture_launch import fixture_options
from reactive_wire_world import compare_control_effect, run_episode


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    destination=parser.parse_args().output
    if destination.exists():
        raise FileExistsError(destination)
    session = "reactive.fixture"
    runs = []
    for scenario, fixture in (
        ("free-corridor", "advance"),
        ("pedestrian-crossing", "advance"),
        ("pedestrian-crossing", "yield_then_resume"),
        ("pedestrian-crossing", "stop"),
    ):
        result = run_episode(scenario, **fixture_options(fixture, session))
        result["scripted_policy"] = fixture
        runs.append(result)
    proof = compare_control_effect(runs[1], runs[2])
    if not (proof["control_effect_proved"]
            and [run["metrics"]["success"] for run in runs] == [True, False, True, False]
            and runs[1]["metrics"]["first_contact_us"] is not None
            and all(run["metrics"]["transport_or_binding_failure"] is None for run in runs)):
        raise RuntimeError("The scripted smoke failed its local contrast")
    report = {
        "scope": "Scripted wire and actuator contrast only; no learned weights or official routes",
        "runs": runs,
        "controlled_contrast": proof,
    }
    encoded = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    with destination.open("xb") as output:
        output.write(encoded)
    print(json.dumps({
        "receipt": str(destination),
        "sha256": sha256(encoded).hexdigest(),
        "metrics": [{"scenario": run["scenario"], "fixture": run["scripted_policy"], **run["metrics"]} for run in runs],
        "causality": {key: proof[key] for key in ("first_control_difference_us", "next_us", "changed_cameras",
                                                 "next_pose_xyz_rpy_ue", "next_pixel_sha256")},
    }, indent=2))


if __name__ == "__main__":
    main()
