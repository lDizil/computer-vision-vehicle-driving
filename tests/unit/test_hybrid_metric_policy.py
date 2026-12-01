import pytest

from hybrid_drive.contracts.motion import EgoMotion
from hybrid_drive.contracts.planning import Candidate, CandidateSet
from hybrid_drive.contracts.trajectory import Pose2D, Trajectory
from hybrid_drive.experiments.hybrid_replay import CandidateEvidence
from hybrid_drive.fast.forecast_proposals import ForecastObject
from hybrid_drive.experiments.hybrid_metric_policy import decide_with_metric


def setup(slow_overlap=None):
    plan = CandidateSet("test-plan", "test-scene", 0, Pose2D(0,0,0), (
        Candidate("base", Trajectory([[6*t, 0, 0] for t in (.5,1,1.5,2,2.5)], .5)),
        Candidate("alt", Trajectory([[6*t-.75*t*t, 0, 0] for t in (.5,1,1.5,2,2.5)], .5)),
    ))
    evidence = {"base": CandidateEvidence(1., None, .1),
                "alt": CandidateEvidence(-1., slow_overlap, .2 if slow_overlap is None else -.1)}
    return plan, EgoMotion(6,0,0,0), evidence


def actor(x):
    return ForecastObject("observed_actor", (x,0,1), (2.,3.,1.5), 0., (0.,0.), .8)


@pytest.mark.parametrize(("actors", "fast_guard", "reason", "chosen"), [
    ((actor(18.),), None, "observed_actor_supports_relative_veto", "alt"),
    ((actor(11.),), None, "independent_actor_interferes_with_alternative", "base"),
    ((), None, "no_positive_independent_witness_on_fast_path", "base"),
    ((actor(18.),), .5, "fast_geometry_guard", "base"),
])
def test_joint_policy_requires_relative_preference_and_nonconflicting_actual_observer(actors, fast_guard, reason, chosen):
    plan, motion, evidence = setup(fast_guard)
    pin = plan.candidates_hash
    out = decide_with_metric(plan, motion, evidence, actors)
    assert out["metric_joint"]["selected_id"] == chosen
    assert out["reason"] == reason
    assert out["metric_joint"]["applied_veto_ids"] == (["base"] if chosen=="alt" else [])
    assert pin == plan.candidates_hash
