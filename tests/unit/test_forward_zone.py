from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from hybrid_drive.experiments.forward_advisory import ZONE_MODEL_VERSION, review_forecast
from hybrid_drive.experiments.forward_zone import _stopped_tail_clear
from hybrid_drive.fast.forecast_proposals import ForecastObject, ForecastProposals, ProposalDiagnostic
from hybrid_drive.fast.scene_payload import RoadEvidence
from hybrid_drive.safety.timed_contact import measure_timed_contacts
from test_forward_advisory import (
    EPOCH, ScriptedModel, textured_crossing_frame, trajectory, visual_warning, with_boxes,
)


def with_explicit_diagnostics(ready):
    # Synthetic forward model; put its scripted trajectory evidence on the same ABI as Fast.
    contacts = measure_timed_contacts(ready.plan, ready.forecast.scene.boxes)
    rows = []
    for name, gaps in zip(contacts.candidate_ids, contacts.gaps, strict=True):
        hits = (gaps <= 0.).any(axis=0)
        rows.append(ProposalDiagnostic(name, float(gaps.min()),
                                       next((t for t, hit in zip(contacts.times_s,hits,strict=True) if hit),None),
                                       int(hits.sum()), tuple(a for a, hit in zip(contacts.actor_ids,(gaps <= 0.).any(axis=1),strict=True) if hit)))
    base = ForecastProposals(ready.plan, tuple(rows), len(contacts.actor_ids),
                             all(row.first_overlap_s is not None for row in rows), "test")
    output = SimpleNamespace(scene=ready.forecast.scene, paired_road=ready.forecast.paired_road, base=base,
                             current_road=ready.forecast.scene.road, onroad_probability=.6)
    return replace(ready, forecast=output)


def early(visual_warning):
    _, publication, history, _ = visual_warning
    last, actor = textured_crossing_frame(3.)
    history = (*history[:6], last)
    prepared = ScriptedModel().prepare_fast(history[-2], last)
    # The source direction was an estimate, not the current measured velocity.
    track = replace(publication.event.track, velocity=(-.24, .9, 0.))
    event = replace(publication.event, track=track)
    return with_explicit_diagnostics(with_boxes(prepared, (actor,))), replace(publication, event=event, received_monotonic_s=2.6), history


def review(ready, publication, history, *, zone=True, clock=lambda: 3.):
    return review_forecast(ready, publication, epoch_id=EPOCH, clock=clock, camera_history=history,
                           use_conflict_zone=zone)


def test_current_motion_confirms_zone_before_full_old_window_fits(visual_warning):
    ready, pub, history = early(visual_warning)
    assert review(ready, pub, history, zone=False).disposition == "risk_window_outside_fresh_horizon"

    verdict = review(ready, pub, history)
    assert verdict.disposition == "applied_fresh_forecast", verdict
    assert verdict.camera.status == "confirmed"
    assert verdict.camera.steps == 2  # Only the three freshest exposures.
    assert verdict.arbitration.selection.candidate_id == "brake"
    request = verdict.arbitration.slow.request
    assert request.model_version == ZONE_MODEL_VERSION
    assert request.plan.candidates_hash == ready.plan.candidates_hash != pub.event.source_plan_sha256


@pytest.mark.parametrize(("fault", "reason"), [
    ("zone_moved", "zone_no_current_overlap"),
    ("ambiguous", "zone_ambiguous_current_overlap"),
    ("late", "expired_wall_age"),
    ("image", "zone_visual_motion_unconfirmed"),
    ("missing_history", "zone_missing_fresh_observations"),
    ("travel_later", "zone_no_supported_fresh_change"),
    ("unknown_road", "zone_no_supported_fresh_change"),
    ("all_current_road_unknown", "zone_no_supported_fresh_change"),
    ("missing_current_road", "zone_missing_current_road_evidence"),
    ("dense_overlap", "zone_no_supported_fresh_change"),
    ("foreign_dense", "zone_missing_dense_fast_evidence"),
    ("expiry_during_arbitration", "expired_during_arbitration"),
])
def test_unconfirmed_zone_uses_same_frame_fast(visual_warning, fault, reason):
    ready, pub, history = early(visual_warning)
    clock = lambda: 3.
    actor, = ready.forecast.scene.boxes
    if fault == "zone_moved":
        track = replace(pub.event.track, center=(23., 20., .85))
        pub = replace(pub, event=replace(pub.event, track=track))
    elif fault == "ambiguous":
        ready = with_boxes(ready, (actor, replace(actor, object_id="unresolved-neighbor")))
    elif fault == "late":
        clock = lambda: 6.
    elif fault == "image":
        last, _ = textured_crossing_frame(3., occluded=True)
        history = (*history[:-1], last)
        ready = with_boxes(ScriptedModel().prepare_fast(history[-2], last), (actor,))
    elif fault == "missing_history":
        history = history[-2:]
    elif fault == "travel_later":
        a, b = ready.plan.candidates
        plan = replace(ready.plan, candidates=(a, replace(b, trajectory=trajectory(ready.motion.vx_mps, 1.3))))
        scene = replace(ready.forecast.scene, plan=plan)
        ready = replace(ready, plan=plan, forecast=SimpleNamespace(scene=scene, paired_road=ready.forecast.paired_road))
        ready = with_explicit_diagnostics(ready)
        covered = replace(pub, event=replace(pub.event, risk_end_s=15.5))
        assert review(ready, covered, history).arbitration.slow.used
    elif fault == "unknown_road":
        ready.forecast.paired_road.assessments["brake"].unknown_samples = 1
    elif fault == "all_current_road_unknown":
        current = ready.forecast.current_road
        ready.forecast.current_road = RoadEvidence(
            current.grid, current.drivable, current.lane_divider, np.zeros_like(current.known))
    elif fault == "missing_current_road":
        ready.forecast.current_road = None
    elif fault == "dense_overlap":
        a, b = ready.forecast.base.diagnostics
        ready.forecast.base = replace(ready.forecast.base, diagnostics=(
            a, replace(b, first_overlap_s=2.125, min_axis_gap_m=-.08, overlap_sample_count=1,
                       overlapping_object_ids=(actor.object_id,))))
    elif fault == "foreign_dense":
        ready.forecast.base = replace(ready.forecast.base, plan=replace(ready.plan, plan_id="unrelated"))
    elif fault == "expiry_during_arbitration":
        clock = iter((3., 3., 3.051)).__next__

    result = review(ready, pub, history, clock=clock)
    assert result.disposition == reason, result
    assert not result.arbitration.slow.used
    assert result.arbitration.selection.candidate_id == "maintain"

def test_stationary_short_tail_rejects_an_approaching_actor():
    ego = np.array((2.667, 0., 0.))
    actor = ForecastObject("approaching", (11.2, 0., 1.), (1., 2., 2.), 0., (-1.5, 0.), .9)
    assert _stopped_tail_clear(ego, (actor,), 2.5, 2.5, .25)
    assert not _stopped_tail_clear(ego, (actor,), 2.5, 2.75, .25)
    other_lane = replace(actor, center_xyz=(11.2, 3.5, 1.))
    assert _stopped_tail_clear(ego, (other_lane,), 2.5, 2.75, .25)
