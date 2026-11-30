import pytest

from hybrid_drive.contracts.motion import EgoMotion
from hybrid_drive.contracts.planning import Candidate, CandidateSet
from hybrid_drive.contracts.trajectory import Pose2D, Trajectory
from hybrid_drive.experiments.hybrid_replay import CandidateEvidence, replay_plan


def make_plan(*, impossible=()):
    nominal = [[2 * dt, 0, 0] for dt in (.5, 1., 1.5, 2., 2.5)]
    bad = [[30 * dt, 0, 0] for dt in (.5, 1., 1.5, 2., 2.5)]
    candidates = tuple(Candidate(name, Trajectory(bad if name in impossible else nominal, .5))
                       for name in ("a", "b", "c"))
    return CandidateSet("plan", "scene", 12., Pose2D(0, 0, 0), candidates)


MOTION = EgoMotion(2., 0., 0., 0.)


def test_relative_mask_switches_only_within_same_immutable_plan():
    plan = make_plan()
    pin = plan.candidates_hash
    roles = replay_plan(plan, MOTION, {
        "a": CandidateEvidence(.4, None, .5),
        "b": CandidateEvidence(.3, None, .7),
        "c": CandidateEvidence(-.1, None, .8),
    })
    assert roles["arms"]["fast"]["selected_id"] == "a"
    assert roles["arms"]["hybrid"] == {
        "selected_id": "c", "status": "candidate", "slow_disposition": "applied", "applied_veto_ids": ["a", "b"],
    }
    assert roles["arms"]["hybrid"] == roles["arms"]["slow_unchecked"]
    assert plan.candidates_hash == pin


@pytest.mark.parametrize("now,preferred,reason", [
    ((None, .1), (.5, -.3), "earlier_fast_forecast_contact"),
    ((1.5, -.1), (1., -.2), "earlier_fast_forecast_contact"),
    ((None, None), (None, None), "insufficient_fast_geometry"),
])
def test_guard_refuses_relative_override_when_fast_evidence_cannot_support_it(now, preferred, reason):
    roles = replay_plan(make_plan(), MOTION, {
        "a": CandidateEvidence(.4, *now),
        "b": CandidateEvidence(-.1, *preferred),
        "c": CandidateEvidence(.3, None, .8),
    })
    assert roles["guard"] == {"requested_id": "b", "reason": reason}
    assert roles["arms"]["slow_unchecked"]["selected_id"] == "b"
    assert roles["arms"]["hybrid"]["selected_id"] == "a"
    assert roles["arms"]["hybrid"]["applied_veto_ids"] == []
    assert roles["arms"]["hybrid"]["slow_disposition"] == "unknown_result"


def test_slow_never_revives_a_kinematic_reject_and_ties_do_not_switch():
    roles = replay_plan(make_plan(impossible=("b",)), MOTION, {
        "a": CandidateEvidence(1., None, 1.),
        "b": CandidateEvidence(-10., None, 1.),
        "c": CandidateEvidence(1., None, 1.),
    })
    assert roles["kinematic_rejections"] == ["b"]
    assert roles["guard"] == {"requested_id": "a", "reason": "slow_agrees"}
    assert all(arm["selected_id"] == "a" and arm["applied_veto_ids"] == [] for arm in roles["arms"].values())


def test_no_eligible_candidate_reports_fallback_not_invented_selection():
    evidence = dict.fromkeys(("a", "b", "c"), CandidateEvidence(0., None, None))
    roles = replay_plan(make_plan(impossible=("a", "b", "c")), MOTION, evidence)
    assert roles["guard"] == {"requested_id": None, "reason": "no_competing_admissible_candidate"}
    assert all(arm["selected_id"] is None and arm["status"] != "candidate" for arm in roles["arms"].values())


def test_missing_candidate_evidence_is_rejected():
    with pytest.raises(ValueError, match="exactly"):
        replay_plan(make_plan(), MOTION, {"a": CandidateEvidence(0., None, None)})
