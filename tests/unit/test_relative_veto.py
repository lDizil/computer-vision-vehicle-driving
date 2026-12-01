from dataclasses import replace

import pytest

from hybrid_drive.contracts.motion import EgoMotion
from hybrid_drive.contracts.planning import Candidate, CandidateSet
from hybrid_drive.contracts.slow import RiskStatus, SlowRequest, SlowResult
from hybrid_drive.contracts.trajectory import Pose2D, Trajectory
from hybrid_drive.experiments.hybrid_disagreement import bind_independent, replay_disagreement
from hybrid_drive.experiments.hybrid_metric_policy import sampled_actor_evidence
from hybrid_drive.experiments.hybrid_replay import CandidateEvidence, replay_plan
from hybrid_drive.fast.forecast_proposals import ForecastObject
from hybrid_drive.safety.arbiter import SafetyArbiter, SlowDisposition
from hybrid_drive.safety.fallback import BrakingConfig
from hybrid_drive.safety.kinematics import KinematicLimits
from hybrid_drive.safety.relative_veto import Grounding, PathMeasurement, SceneMeasurements, ground_relative_veto


@pytest.fixture
def context():
    times = (.5, 1., 1.5, 2., 2.5)
    lead = Candidate("maintain", Trajectory([[6*t, 0, 0] for t in times], .5))
    alternate = Candidate("brake", Trajectory([[6*t-.75*t*t, 0, 0] for t in times], .5))
    plan = CandidateSet("plan", "capture", 35., Pose2D(0,0,0), (lead, alternate))
    request = SlowRequest("audit", plan, 3., 4., 35., "test-paired-model")
    proposal = SlowResult("audit", "capture", "plan", plan.candidates_hash, "test-paired-model",
                          RiskStatus.VETO, ("maintain",), "Untrusted prose, not proof")
    fast = SceneMeasurements("capture", 35., "plan", plan.candidates_hash, {
        "maintain": PathMeasurement(None, .4), "brake": PathMeasurement(None, 1.4),
    })
    return request, proposal, fast


@pytest.mark.parametrize(("before", "after", "reason", "accept"), [
    ((1., -.2), (None, .2), Grounding.SUPPORTS_CONTACT_REMOVAL, True),
    ((None, .6), (None, 1.2), Grounding.SUPPORTS_SEPARATION_INCREASE, True),
    ((None, 2.), (None, 3.), Grounding.INCONCLUSIVE, False),
    ((None, .4), (None, .55), Grounding.INCONCLUSIVE, False),
    ((None, .4), (None, .2), Grounding.INCONCLUSIVE, False),
    ((None, None), (None, None), Grounding.NO_INDEPENDENT_MEASUREMENT, False),
    ((.5, -.1), (1.5, -.1), Grounding.INDEPENDENT_ALTERNATIVE_CONFLICT, False),
])
def test_geometry_not_untrusted_prose_grounds_relative_veto(context, before, after, reason, accept):
    request, proposal, fast = context
    peer = replace(fast, paths={"maintain": PathMeasurement(*before), "brake": PathMeasurement(*after)})
    audit = ground_relative_veto(request, proposal, ("maintain", "brake"), fast, peer)
    assert audit.grounding is reason
    assert audit.response.vetoed_candidate_ids == (("maintain",) if accept else ())
    assert audit.response.status is (RiskStatus.VETO if accept else RiskStatus.UNKNOWN)
    assert "What if we choose 'brake' instead of 'maintain'?" in audit.response.explanation
    assert "Untrusted" not in audit.response.explanation


def test_both_plans_and_capture_timestamp_must_match_before_applying(context):
    request, proposal, fast = context
    paths = {"maintain": PathMeasurement(.5, 0.), "brake": PathMeasurement(None, 2.)}
    peer = replace(fast, paths=paths)
    for stale in (replace(peer, snapshot_id="other"), replace(peer, ref_time_s=34.5),
                  replace(peer, candidates_hash="0"*64), replace(peer, plan_id="old"),
                  replace(peer, paths={"maintain": PathMeasurement(.5, 0.)}),
                  replace(peer, paths=paths|{"maintain": PathMeasurement(5., 0.)})):
        audit = ground_relative_veto(request, proposal, ("maintain", "brake"), fast, stale)
        assert audit.grounding is Grounding.WRONG_SCENE
        assert not audit.response.vetoed_candidate_ids
    mismatch = ground_relative_veto(request, replace(proposal, snapshot_id="other"), ("maintain", "brake"), fast, peer)
    assert mismatch.grounding is Grounding.INVALID_PROPOSAL


def test_frozen_plan_and_timing_check_still_own_control(context):
    request, proposal, fast = context
    peer = replace(fast, paths={"maintain": PathMeasurement(.5, 0.), "brake": PathMeasurement(None, 2.)})
    order = ("maintain", "brake")
    conflicting = replace(fast, paths=dict(fast.paths)|{"brake": PathMeasurement(.5, -.3)})
    assert ground_relative_veto(request, proposal, order, conflicting, peer).grounding is Grounding.FAST_ALTERNATIVE_CONFLICT
    supported = ground_relative_veto(request, proposal, order, fast, peer)
    arbiter = SafetyArbiter(KinematicLimits(.5,20,8,20), BrakingConfig(4,4))
    a = {"request":request, "result":supported.response, "received_at_monotonic_s":3.5,
         "now_monotonic_s":3.5, "now_sim_s":35.}
    current = arbiter.decide(request.plan, EgoMotion(6,0,0,0), **a)
    assert current.selection.candidate_id == "brake"
    for changed, disposition in (({"now_monotonic_s":4.1}, SlowDisposition.DEADLINE_EXCEEDED),
                                 ({"now_sim_s":35.1}, SlowDisposition.SIM_EXPIRED)):
        late = arbiter.decide(request.plan, EgoMotion(6,0,0,0), **(a|changed))
        assert late.selection.candidate_id == "maintain"
        assert late.slow.disposition is disposition


def test_mask_cannot_skip_a_distinct_unverified_candidate(context):
    request, proposal, _ = context
    original = request.plan.candidates
    between = Candidate("middle", original[0].trajectory)
    plan = replace(request.plan, candidates=(original[0], between, original[1]))
    request = replace(request, plan=plan)
    proposal = replace(proposal, candidates_hash=plan.candidates_hash, vetoed_candidate_ids=("maintain", "middle"))
    paths = {"maintain": PathMeasurement(.5, -.1), "middle": PathMeasurement(None, 2.3),
             "brake": PathMeasurement(None, 2.)}
    witness = SceneMeasurements("capture", 35., "plan", plan.candidates_hash, paths)
    order = ("maintain", "middle", "brake")
    audit = ground_relative_veto(request, proposal, order, witness, witness)
    assert audit.grounding is Grounding.INTERMEDIATE_NOT_WORSE
    assert audit.ungrounded_id == "middle"
    assert audit.response.vetoed_candidate_ids == ()
    invalid = replace(proposal, vetoed_candidate_ids=("maintain", "brake"))
    assert ground_relative_veto(request, invalid, order, witness, witness).grounding is Grounding.INVALID_PROPOSAL
    assert ground_relative_veto(request, proposal, order[:2], witness, witness).grounding is Grounding.NO_ELIGIBLE_ALTERNATIVE


def test_measured_near_miss_can_change_choice_without_changing_comparison_arms(context):
    request, _, _ = context
    plan = request.plan
    actor = ForecastObject("observed", (20.8,0.,1.), (2.,3.,1.5), 0., (0.,0.), .8)
    pair = bind_independent(plan, sampled_actor_evidence(plan, (actor,)),
                            reference_snapshot_id="capture", reference_time_s=35.)
    evidence = {"maintain": CandidateEvidence(1., None, None), "brake": CandidateEvidence(-1., None, None)}
    motion = EgoMotion(6,0,0,0)
    baseline = replay_plan(plan, motion, evidence)
    comparison = replay_disagreement(plan, motion, evidence, pair)
    assert {name:comparison["arms"][name] for name in baseline["arms"]} == baseline["arms"]
    assert comparison["arms"]["grounded"]["selected_id"] == "brake"
    assert comparison["counterfactual"]["grounding"] is Grounding.SUPPORTS_SEPARATION_INCREASE


def test_later_contact_or_directional_offroad_still_blocks_a_switch(context):
    request, proposal, fast = context
    peer_paths = {"maintain": PathMeasurement(.5, -.1), "brake": PathMeasurement(None, 1.5)}
    peer = replace(fast, paths=peer_paths)
    order = ("maintain", "brake")
    shared = replace(fast, paths=peer_paths | {"brake": PathMeasurement(1.5, -1.)})
    assert ground_relative_veto(request, proposal, order, shared, peer).grounding is Grounding.FAST_ALTERNATIVE_CONFLICT
    shared = replace(fast, paths=peer_paths, road_preference_edges=(("maintain", "brake"),))
    assert ground_relative_veto(request, proposal, order, shared, peer).grounding is Grounding.FAST_ROAD_CONFLICT


def test_when_both_forecasts_conflict_on_every_option_selection_is_explicitly_unavailable(context):
    request, _, fast = context
    evidence = {"maintain": CandidateEvidence(1., .5, -.5), "brake": CandidateEvidence(-1., 1., -.2)}
    peer = replace(fast, paths={"maintain": PathMeasurement(.5,-.2), "brake": PathMeasurement(1.5,-.1)})
    comparison = replay_disagreement(request.plan, EgoMotion(6,0,0,0), evidence, peer)
    assert comparison["arms"]["fast"]["selected_id"] == "maintain"
    assert comparison["arms"]["grounded"]["selected_id"] is None
    assert comparison["arms"]["grounded"]["status"] == "no_supported_path"
    assert comparison["counterfactual"]["grounding"] is Grounding.NO_SUPPORTED_PATH
