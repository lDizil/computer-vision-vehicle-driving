"""Only short, single, stable rear overlaps while braking may skip a recheck."""
from dataclasses import replace
import numpy as np
import pytest

from carla_wire import FrameStamp
from hybrid_drive.fast.forecast_proposals import (ForecastObject, InitialOverlap, contact_diagnostic,
                                                  propose_from_forecast)
from hybrid_drive.experiments.curved_fast import TurnObservation, curved_candidate, curved_diagnostics
from hybrid_drive.contracts.trajectory import Pose2D
from hybrid_drive.contracts.motion import EgoMotion
from study.adaptive_trigger import Schedule
from study.policy import TriggerEvidence

BRAKE = (0.,0.,.18)
BOX = ForecastObject("cell-7-16",(-.6,1.3,0.),(1.7,4.5,1.6),.5,(4.,.1),.3)
HIT = InitialOverlap(BOX,-.6,-1.2,10)
NOW = TriggerEvidence(0.,2,4,"brake",(HIT,))


def stamp(i):
    return FrameStamp('check',i,i*50_000)


def reviewed():
    state, check = Schedule().observe(stamp(1),NOW,BRAKE)
    assert check.reason=='contact'
    return state.submitted(check).answered(stamp(1), False, no_proposal=True)


def test_refresh_does_not_slide_when_skipping():
    state = reviewed()
    for i in range(2,6):
        state, check = state.observe(stamp(i), NOW, BRAKE)
        assert check.reason is None and check.repeat
    state, check = state.observe(stamp(6), NOW, BRAKE)
    assert check.reason=='contact'
    assert state.observe(stamp(7),NOW,BRAKE)[1].reason=='contact'


@pytest.mark.parametrize('evidence,control', [
    (replace(NOW,initial_overlaps=()),BRAKE),
    (replace(NOW,next_entry_s=.125),BRAKE),
    (replace(NOW,initial_overlaps=(HIT,HIT)),BRAKE),
    (replace(NOW,lead='ease_off'),BRAKE),
    (replace(NOW,initial_overlaps=(replace(HIT,initial_samples=11),)),BRAKE),
    (replace(NOW,initial_overlaps=(replace(HIT,gap_m=-.85),)),BRAKE),
    (replace(NOW,initial_overlaps=(replace(HIT,worst_gap_m=-1.5),)),BRAKE),
    (replace(NOW,initial_overlaps=(replace(HIT,actor=replace(BOX,object_id='other')),)),BRAKE),
    (replace(NOW,initial_overlaps=(replace(HIT,actor=replace(BOX,velocity_xy=(3.,1.))),)),BRAKE),
    (replace(NOW,initial_overlaps=(replace(HIT,actor=replace(BOX,center_xyz=(0.,1.3,0.))),)),BRAKE),
    (replace(NOW,fast_contact_time_s=2.5),BRAKE),
    (NOW,None), (NOW,(.1,0.,.18)), (NOW,(0.,0.,.10)), (NOW,(0.,.3,0.)), (NOW,(0.,0.,0.))
])
def test_new_threat_or_changed_control_always_rechecks(evidence,control):
    _, check = reviewed().observe(stamp(2),evidence,control)
    assert check.reason=='contact' and not check.repeat


def test_recheck_after_gap_busy_unanswered_or_alternative():
    state, check = Schedule().observe(stamp(1),NOW,BRAKE)
    submitted = state.submitted(check)
    for s in (state,submitted,submitted.answered(stamp(1),False),submitted.answered(stamp(1),True)):
        assert s.observe(stamp(2),NOW,BRAKE)[1].reason=='contact'
    assert reviewed().observe(stamp(3),NOW,BRAKE)[1].reason=='contact'
    assert reviewed().observe(FrameStamp('new',2,100_000),NOW,BRAKE)[1].reason=='contact'
    assert reviewed().observe(stamp(2),replace(NOW,occluded_cells=3),BRAKE)[1].reason=='visibility_worsened'


def test_slow_drift_is_compared_to_the_last_answer_not_only_previous_capture():
    state = reviewed()
    for i in range(2,5):
        hit = replace(HIT,actor=replace(BOX,center_xyz=(-.6,1.3+(i-1)*.1,0.)))
        state, check = state.observe(stamp(i),replace(NOW,initial_overlaps=(hit,)),BRAKE)
        assert check.repeat == (i<4)


def test_reentry_during_an_uninterrupted_combined_overlap():
    gaps=np.array([[-.4, .1,-.3],[-.2,-.2,-.2]])
    d=contact_diagnostic('brake',gaps,np.array([0.,.125,.25]),[BOX,replace(BOX,object_id='second')])
    assert (d.first_overlap_s,d.overlap_sample_count,d.min_axis_gap_m)==(0.,3,-.4)
    assert d.next_entry_s==.25
    assert [a.initial_samples for a in d.initial_overlaps]==[1,3]


def test_short_crossing_hidden_by_existing_contact_straight_and_arc():
    # The crossing box at y=2.5 enters at .125s and leaves before .5s.
    inside=replace(BOX,center_xyz=(-.5,0.,0.),velocity_xy=(0.,0.),yaw=0.)
    crossing=ForecastObject('other',(1.,2.5,0.),(.4,.4,1.),0.,(0.,-15.),.8)
    result=propose_from_forecast('s',1,Pose2D(0.,0.,0.),2.,[inside,crossing])
    path=next(c for c in result.plan.candidates if c.candidate_id=='maintain')
    straight=next(d for d in result.diagnostics if d.candidate_id=='maintain')
    turn=TurnObservation(.05,0.,0.,0.)
    arc=curved_candidate(path,turn)
    curved,=curved_diagnostics((arc,),turn,[inside,crossing],EgoMotion(2.,0.,0.,0.),maintain=path)
    for d in (straight,curved):
        assert d.first_overlap_s==0. and d.next_entry_s==.125
        assert d.initial_overlaps[0].actor.object_id==inside.object_id
        assert len(d.initial_overlaps)==1 and set(d.overlapping_object_ids)=={'other','cell-7-16'}
