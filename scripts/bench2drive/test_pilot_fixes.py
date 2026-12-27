"""Protocol regressions for the simulator pilot. No simulator or weights needed."""
from dataclasses import replace
from types import SimpleNamespace
import json

import numpy as np
import pytest

from carla_steering import SimulatorLongitudinalProfile
from hybrid_drive.contracts.motion import EgoMotion
from hybrid_drive.contracts.slow import SlowRequest
from hybrid_drive.contracts.trajectory import Pose2D
from hybrid_drive.experiments.curved_fast import TurnObservation, curved_candidate, curved_diagnostics
from hybrid_drive.fast.forecast_proposals import ForecastObject, propose_from_forecast
from hybrid_drive.safety.timed_contact import measure_timed_contacts
from hybrid_drive.safety.timed_veto import ground_timed_alternatives
from study import policy
from study.route_trace import read_trace
from test_carla_live_worker import open_worker, packet
from test_study_analysis import write_trace
from test_study_policy import StudyFixture


def box(name, x, y, vy=0., size=.5):
    return ForecastObject(name,(x,y,1.),(size,size,1.),0.,(0.,vy),.9)


def comparison(speed, actors, alternative):
    forecast = propose_from_forecast('fixture',0,Pose2D(0.,0.,0.),speed,actors,initial_acceleration_mps2=0.)
    candidates={c.candidate_id:c for c in forecast.plan.candidates}
    plan=replace(forecast.plan,candidates=(candidates['maintain'],candidates[alternative]))
    return plan,forecast.diagnostics


def test_controller_scope_for_unchanged_fast_must_not_retire_slow():
    pedals=SimulatorLongitudinalProfile((0.,2.,5.),(0.,.3,.4),.6,.65,.18,.45,.05)
    with open_worker(StudyFixture(),study_mode='D',longitudinal_profile=pedals,
                     paused_simulator=True,same_frame_wait_s=.2) as w:
        w.handle(packet())
        r=w.handle(packet(11))
        assert w.last_frame_trace['worker_status']=='slow_kept_fast'
        assert r.status=='controller_scope' and r.control==(0.,0.,1.)
        assert 'retired_slow' not in w.last_frame_trace


def test_equal_pedals_with_different_ids_and_no_lease(tmp_path):
    write_trace(tmp_path,100,'D',.1,slow=True)
    file=tmp_path/'worker.log'
    lines=file.read_text().splitlines()
    row=json.loads(lines[2].removeprefix('MV_FRAME_TRACE '))
    row.pop('lease')
    row['fast_fallback_control']=row['control']
    lines[2]='MV_FRAME_TRACE '+json.dumps(row)
    file.write_text('\n'.join(lines))
    counts=read_trace(tmp_path).counts()
    assert counts['slow_launch_ticks']==1
    assert counts['slow_intervention_returned_ticks']==0
    assert counts['slow_same_control_ticks']==1


@pytest.mark.parametrize('speed,actor,alternative,expected',[
    (4.,box('crossing',9.,12.5,-10.),'accelerate',1.25),
    (2.,box('crossing',-.475,3.75,-10.,.4),'brake',.375),
])
def test_fast_witness_between_the_waypoints_cannot_disappear(speed, actor, alternative, expected):
    plan,diag=comparison(speed,[actor],alternative)
    path=next(d for d in diag if d.candidate_id==alternative)
    assert path.first_overlap_s==expected
    coarse=measure_timed_contacts(plan,[actor])
    assert not coarse.compare('maintain',alternative,frozenset()).introduced
    fine=measure_timed_contacts(plan,[actor],diagnostics=diag)
    assert fine.matches(plan)
    assert fine.compare('maintain',alternative,frozenset()).introduced.t_s==expected
    assert np.allclose(fine.gaps[:,:,::4],coarse.gaps)


def test_wrong_or_missing_dense_path_rejected():
    plan,diag=comparison(4.,[],'accelerate')
    bad=replace(diag[0],dense_poses=diag[0].dense_poses[:-1])
    with pytest.raises(ValueError):
        measure_timed_contacts(plan,[], diagnostics=(bad,*diag[1:]))
    with pytest.raises(ValueError):
        measure_timed_contacts(plan,[], diagnostics=())


def test_dense_turn_matches_the_actual_bank_and_straight_zero_curvature():
    actor=box('crossing',9.,12.5,-10.)
    plan,diag=comparison(4.,[actor],'accelerate')
    for k in (0.,.05,-.05):
        turn=TurnObservation(k,.5,2.,k*2.)
        arcs=tuple(curved_candidate(c,turn) for c in plan.candidates)
        arc_plan=replace(plan,candidates=arcs)
        geometry=curved_diagnostics(arcs,turn,[actor],EgoMotion(4.,0.,0.,0.))
        dense=measure_timed_contacts(arc_plan,[actor],diagnostics=geometry)
        assert np.allclose(dense.gaps[:,:,::4],measure_timed_contacts(arc_plan,[actor]).gaps)
        if k==0.:
            assert np.allclose(dense.gaps,measure_timed_contacts(plan,[actor],diagnostics=diag).gaps)


@pytest.mark.parametrize('side', ['shared','independent'])
def test_d_rejects_a_switch_with_an_extra_midstep_contact(side):
    crossing=box('crossing',9.,12.5,-10.)
    behind=ForecastObject('rear',(-2.,0.,1.),(.5,.5,1.),0.,(4.,0.),.95)
    actors=[crossing] if side=='shared' else []
    peer=[behind] if actors else [behind,crossing]
    plan,diag=comparison(4.,actors,'accelerate')
    request=SlowRequest('fixture',plan,0.,1.,0.,'test')
    def vote(full):
        opts={'diagnostics':diag} if full else {}
        return ground_timed_alternatives(request,('maintain','accelerate'),('accelerate','maintain'),
                measure_timed_contacts(plan,actors,**opts), measure_timed_contacts(plan,peer,**opts),
                frozenset(['rear']),frozenset())
    assert vote(False).disposition=='applied'
    checked=vote(True)
    assert checked.disposition=='no_grounded_switch'
    assert checked.ranked_alternatives[0].verdict==('fast_new_contact' if side=='shared' else 'independent_new_contact')



def test_applied_without_a_baseline_is_not_confirmed(tmp_path):
    write_trace(tmp_path,100,'D',.1,slow=True)
    file=tmp_path/'worker.log'
    lines=file.read_text().splitlines()
    row=json.loads(lines[2].removeprefix('MV_FRAME_TRACE '))
    row.pop('lease')
    lines[2]='MV_FRAME_TRACE '+json.dumps(row)
    file.write_text('\n'.join(lines))
    counts=read_trace(tmp_path).counts()
    assert counts['slow_intervention_returned_ticks']==0
    assert counts['slow_callbacks_ambiguous_fallback']==1
    assert counts['slow_same_control_ticks']==0


def test_bad_fallback_is_not_counted_as_an_intervention(tmp_path):
    write_trace(tmp_path,100,'D',.1,slow=True)
    file=tmp_path/'worker.log'
    lines=file.read_text().splitlines()
    row=json.loads(lines[2].removeprefix('MV_FRAME_TRACE '))
    row['fast_fallback_control']=[0.,.4,0.]
    lines[2]='MV_FRAME_TRACE '+json.dumps(row)
    file.write_text('\n'.join(lines))
    assert read_trace(tmp_path).status=='trace_malformed'


@pytest.mark.parametrize('source',['shared','independent','clear'])
def test_real_d_guard_and_unguarded_c_keep_one_nomination(source):
    from hybrid_drive.experiments.object_time_hybrid import ObjectTimeAdvice, _ScoredObservation
    cross=box('crossing',9.,12.5,-10.)
    rear=ForecastObject('rear',(-2.,0.,1.),(.5,.5,1.),0.,(4.,0.),.95)
    fixed=(cross,) if source=='shared' else ()
    peer=(rear,cross) if source=='independent' else (rear,)
    plan,diag=comparison(4.,fixed,'accelerate')
    request=SlowRequest('fixture',plan,0.,1.,0.,'test')
    e=_ScoredObservation({},None,measure_timed_contacts(plan,fixed),measure_timed_contacts(plan,peer),
        frozenset(['rear']),frozenset(),None,frozenset(),frozenset(),{},peer,None,diag,fixed)
    advice=ObjectTimeAdvice(request,('maintain','accelerate'),'accelerate',e)
    assert advice.unguarded().preferred_candidate_id=='accelerate'
    checked=advice.grounded()
    if source=='clear':
        assert checked.result.preferred_candidate_id=='accelerate'
        return
    assert checked.result.preferred_candidate_id is None
    assert checked.ranked_alternatives[0].verdict==('dense_fast_new_contact' if source=='shared' else 'dense_independent_new_contact')
    assert getattr(checked.ranked_alternatives[0].pairs[0],source).introduced.t_s==1.25


def test_no_mixed_time_grids():
    plan,diag=comparison(4.,[],'accelerate')
    req=SlowRequest('fixture',plan,0.,1.,0.,'test')
    result=ground_timed_alternatives(req,('maintain','accelerate'),('accelerate','maintain'),
        measure_timed_contacts(plan,[],diagnostics=diag),measure_timed_contacts(plan,[]),frozenset(),frozenset())
    assert result.disposition=='wrong_scene'


def test_geometry_only_cannot_switch_into_short_crossing():
    from hybrid_drive.experiments.hybrid_replay import _LIMITS, _BRAKING
    from hybrid_drive.safety.arbiter import SafetyArbiter
    rear=ForecastObject('rear',(-2.,0.,1.),(.5,.5,1.),0.,(4.,0.),.95)
    for actors,expected in [([rear],'accelerate'),([rear,box('crossing',9.,12.5,-10.)],'maintain')]:
        plan,diag=comparison(4.,actors,'accelerate')
        motion=EgoMotion(4.,0.,0.,0.)
        ready=SimpleNamespace(plan=plan,motion=motion,forecast=SimpleNamespace(
            scene=SimpleNamespace(boxes=actors),base=SimpleNamespace(diagnostics=diag),
            paired_road=SimpleNamespace(comparisons=[])))
        fast=SafetyArbiter(_LIMITS,_BRAKING).decide(plan,motion,now_monotonic_s=1.,now_sim_s=0.)
        assert policy._geometry_only(ready,fast).selection.candidate_id==expected


@pytest.mark.parametrize('mode', ['C','D'])
def test_threshold_changes_only_admission_on_one_identical_view(monkeypatch,mode):
    monkeypatch.setattr(policy,'trigger_evidence',lambda *_:policy.TriggerEvidence(None,1,3))
    answers={}
    model=StudyFixture()
    for threshold in (.25,.35):
        with open_worker(model,study_mode=mode,study_threshold=threshold,paused_simulator=True,same_frame_wait_s=.2) as w:
            w.handle(packet())
            w.handle(packet(11))
            answers[threshold]=w.last_frame_trace
    assert model.slow_calls==1
    assert answers[.25]['trigger']=='launched'
    assert answers[.35]['trigger']=='not_triggered'
    for k in ('fast_choice_id','source_sha256','fast_candidates_sha256'):
        assert answers[.25][k]==answers[.35][k]
    for threshold,row in answers.items():
        assert row['occlusion_threshold']==threshold
    assert not policy.TriggerEvidence(None,1,4,threshold=.25).triggered
    with pytest.raises(ValueError):
        policy.StudyPolicy(None,mode,1.,occlusion_threshold=.3)


def test_stationary_front_overlap_is_not_an_incentive_to_speed_up():
    from hybrid_drive.experiments.route_guidance import _priority
    front=box('front',3.5,0.,size=.4)
    forecast=propose_from_forecast('s',0,Pose2D(0.,0.,0.),2.,[front],initial_acceleration_mps2=0.)
    assert forecast.plan.candidates[0].candidate_id=='brake'
    by_id={d.candidate_id:d for d in forecast.diagnostics}
    assert by_id['accelerate'].overlap_sample_count < by_id['brake'].overlap_sample_count
    ordered=sorted(forecast.plan.candidates,key=lambda c:_priority(c,by_id[c.candidate_id],5.,0.))
    assert ordered[0].candidate_id=='brake'
    clear=propose_from_forecast('s',0,Pose2D(0.,0.,0.),2.,[],initial_acceleration_mps2=0.)
    assert clear.plan.candidates[0].candidate_id=='maintain'


def test_expired_before_reply_is_a_real_fast_control(tmp_path):
    write_trace(tmp_path,100,'D',.1,slow=True)
    file=tmp_path/'worker.log'
    lines=file.read_text().splitlines()
    row=json.loads(lines[2].removeprefix('MV_FRAME_TRACE '))
    row.pop('lease')
    row.update(retired_slow='expired_before_worker_reply',slow_disposition='not_requested',
               selected_id='lead',fast_fallback_control=row['control'])
    lines[2]='MV_FRAME_TRACE '+json.dumps(row)
    file.write_text('\n'.join(lines))
    counts=read_trace(tmp_path).counts()
    assert counts['new_plan_ticks_with_choice']==3
    assert counts['slow_intervention_returned_ticks']==counts['slow_same_control_ticks']==0


@pytest.mark.parametrize('mode', ['A','B','C','D'])
def test_common_lockstep_budget_does_not_enable_slow_for_fast_modes(mode):
    with open_worker(StudyFixture(), study_mode=mode, reply_budget_s=30., slow_budget_s=26.,
                     same_frame_wait_s=24., paused_simulator=True) as worker:
        worker.handle(packet())
        worker.handle(packet(11))
        assert (worker.last_frame_trace['trigger'] == 'disabled') == (mode in ('A','B'))
