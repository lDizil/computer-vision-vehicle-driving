from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from carla_adapter import BoundDecision, SensorHistory, translate_control
from carla_live_worker import BenchFrameWorker
from carla_wire import ControlReply
from reactive_occlusion_world import OcclusionWireWorld, VAN_HI, VAN_LO, LONG_OFFSET_M
from reactive_wire_world import REAR_AXLE_IN_ACTOR_UE_M
from hybrid_drive.contracts.planning import Candidate, CandidateSet
from hybrid_drive.contracts.sensors import CameraSnapshot, SurroundView
from hybrid_drive.contracts.trajectory import Pose2D, Trajectory
from hybrid_drive.experiments.forward_advisory import (
    OCCLUSION_MODEL_VERSION, PublishedForecast, SurfaceOcclusionForecast, review_forecast,
)
from hybrid_drive.experiments.hybrid_replay import _LIMITS
from hybrid_drive.experiments.live_forward_session import LiveForwardSession
from hybrid_drive.experiments.object_time_hybrid import ObjectTimeHybrid, PreparedObjectTime
from hybrid_drive.experiments.occlusion_action import first_step_stop_distance, held_envelope_with_ramped_stop, held_step_clear
from hybrid_drive.experiments.occlusion_geometry import inspect_shadow
from hybrid_drive.experiments.occlusion_risk import OcclusionRiskEstimator
from hybrid_drive.experiments.stereo_screen import _fit_screens
from hybrid_drive.fast.forecast_proposals import ForecastObject, ForecastProposals, ProposalDiagnostic, propose_from_forecast
from hybrid_drive.fast.scene_payload import FastScene, RoadEvidence, SceneGrid


SESSION = "shadow-integration"
GRID = SceneGrid(-5., -10., 1., 55, 20)
ROAD = RoadEvidence(GRID, np.full((55,20), .9), np.zeros((55,20)), np.ones((55,20), dtype=bool))


def known_box(snapshot):
    """Test double for the visible-body detector only; no hidden-state inputs."""
    x = (VAN_LO[0] + VAN_HI[0]) / 2 + LONG_OFFSET_M - snapshot.ego_to_world[0,3]
    y = -(VAN_LO[1] + VAN_HI[1]) / 2
    z = (VAN_LO[2] + VAN_HI[2]) / 2
    extent = (VAN_HI[1]-VAN_LO[1], VAN_HI[0]-VAN_LO[0], VAN_HI[2]-VAN_LO[2])
    return ForecastObject("visible-screen", (float(x), y, z), extent, 0., (0.,0.), .95)


class ScriptedInputs(ObjectTimeHybrid):
    def __init__(self):
        super().__init__(None,None,None,None,self)
        self.provides_screen_proposals=True
        self.hypotheses=None

    def observe_screen_proposals(self,snapshot):
        return (known_box(snapshot),),snapshot.content_sha256

    def prepare_fast(self, previous, current):
        speed=current.motion.vx_mps
        paths=[]
        for name,decel in (("maintain",0.),("ease_off",1.2),("brake",3.)):
            t=np.arange(1,6)*.5
            if decel:
                t=np.minimum(t,speed/decel)
            x=t*speed-.5*decel*t*t
            paths.append(Candidate(name,Trajectory(np.column_stack((x,0.*x,0.*x)),.5)))
        ref=Pose2D(float(current.ego_to_world[0,3]),0.,0.)
        plan=CandidateSet(f"shadow-{current.snapshot_id}",current.snapshot_id,current.ref_time_us/1e6,ref,paths)
        base=ForecastProposals(plan,tuple(ProposalDiagnostic(c.candidate_id,None,None,0,()) for c in paths),0,False,"fixture")
        scene=FastScene(current.snapshot_id,current.content_sha256,current.ref_time_us,(),plan,ROAD)
        output=SimpleNamespace(scene=scene,base=base,current_road=ROAD,onroad_probability=.65)
        feats=SimpleNamespace(feature_maps=torch.zeros(1))
        return PreparedObjectTime(previous,current,feats,feats.feature_maps._version,output,plan,current.motion)

    def _actor_regions(self, _features, scene, _current):
        return {actor.object_id for actor in scene.boxes}

    def _scores(self, _features, scene, ids):
        self.hypotheses=scene
        return {name:float(name=="maintain") for name in ids}


@pytest.fixture(scope="module")
def causal_laboratory_frames():
    world=OcclusionWireWorld("occluded-hold",session=SESSION,approach="long",camera_profile="near_stereo")
    history=SensorHistory(session=SESSION,rear_axle_in_actor_ue_m=REAR_AXLE_IN_ACTOR_UE_M,
                          pinhole_verified=True,camera_profile="near_stereo")
    pairs=[]
    for i in range(6):
        packet=world.observe()
        pairs.append(history.accept(packet))
        if i!=5:
            world.apply_reply(packet,ControlReply(packet.stamp,packet.sha256,"candidate",(0.,0.,1. if i==0 else 0.)))
    return world, tuple(pairs)


@pytest.fixture(scope="module")
def observed(causal_laboratory_frames):
    world,pairs=causal_laboratory_frames
    model=ScriptedInputs()
    source=pairs[2]
    ready=model.prepare_fast(source.previous.low,source.current.low)
    computation=OcclusionRiskEstimator(model).inspect(ready,source.previous.high,source.current.high)
    assert computation.disposition=="issued", (computation,inspect_shadow(source.current.high,known_box(source.current.high)))
    assert model.hypotheses.plan.candidates[0].trajectory.times_s[-1]==5.5
    assert {a.object_id for a in model.hypotheses.boxes}=={"visible-screen"}
    target=pairs[-1]
    current=model.prepare_fast(target.previous.low,target.current.low)
    publication=PublishedForecast(computation.event,SESSION,0.,1.8)
    return world,target,current,publication


def review(observed, *, high=None, clock=lambda:2.5):
    _,target,ready,publication=observed
    if high is None:
        high=target.current.high
    return review_forecast(ready,publication,epoch_id=SESSION,occlusion_capture=high,clock=clock)


def test_persistent_shadow_changes_an_actual_held_step_using_only_a_fresh_plan(observed):
    world,target,ready,publication=observed
    result=review(observed)
    assert result.disposition=="applied_fresh_forecast", result
    assert result.arbitration.selection.candidate_id=="ease_off"
    assert result.shadow.baseline_margin_m<0.<result.shadow.preferred_margin_m
    request=result.arbitration.slow.request
    assert request.model_version==OCCLUSION_MODEL_VERSION
    assert request.plan.candidates_hash==ready.plan.candidates_hash!=publication.event.source_plan_sha256
    assert request.plan.candidates[0].trajectory.times_s[-1]==2.5

    packet=world.observe()
    reply=translate_control(target.current,ready.plan,BoundDecision.for_frame(target.current,result.arbitration),
                            opened_s=2.49,now_s=2.51,deadline_s=3.,limits=_LIMITS)
    assert reply.control==pytest.approx((0.,0.,.2))
    assert world.apply_reply(packet,reply)==10
    next_packet=world.observe()
    assert next_packet.navigation.pose_xyz_rpy_ue[0]-packet.navigation.pose_xyz_rpy_ue[0]==pytest.approx(2.35)
    assert any(first!=next for first,next in zip(packet.bgra,next_packet.bgra,strict=True))


def test_same_clock_and_pose_do_not_bind_substituted_pixels_to_shadow_authority(observed):
    _,target,_,_=observed
    latest=target.current.high
    view=latest.views[1]
    changed=SurroundView(view.direction,view.calibration,np.zeros_like(view.rgb))
    unrelated=CameraSnapshot(latest.snapshot_id,latest.ref_time_us,latest.ego_to_world,latest.motion,
                             (latest.views[0],changed,*latest.views[2:]),rig_id=latest.rig_id)
    result=review(observed,high=unrelated)
    assert result.disposition=="unbound_shadow_pixels"
    assert result.arbitration.selection.candidate_id=="maintain" and not result.arbitration.slow.used


def test_a_persistent_cause_expires_instead_of_authorizing_other_commands(observed):
    stale=review(observed,clock=lambda:6.)
    assert stale.disposition=="expired_wall_age"
    assert stale.arbitration.selection.candidate_id=="maintain" and not stale.arbitration.slow.used


def test_actual_braking_travel_is_not_negative_after_stopping():
    motion=SimpleNamespace(vx_mps=1.,vy_mps=0.)
    # The actuator brakes at -4 m/s² but clamps speed at zero; a zero plan
    # displacement does not imply a zero physical step.
    stopping=Candidate("stop",Trajectory(((0.,0.,0.),(0.,0.,0.)), .5))
    assert first_step_stop_distance(stopping,motion)==pytest.approx(.125)


def test_braking_reserve_includes_the_time_needed_to_build_up_deceleration(observed):
    _,_,ready,_=observed
    coast,ease,brake=ready.plan.candidates
    assert first_step_stop_distance(coast,ready.motion,reserve_next_capture=True)==pytest.approx(7.5+25./6.)
    # Even just the first .5 s of fallback is equivalent to -1, not -3 m/s².
    # Thereafter pretending -3 becomes immediately available still underestimates reach.
    optimistic=7.5+2.375+4.5**2/6.
    assert held_envelope_with_ramped_stop(coast,ready.motion)>optimistic
    assert (held_envelope_with_ramped_stop(brake,ready.motion)<held_envelope_with_ramped_stop(ease,ready.motion)
            <held_envelope_with_ramped_stop(coast,ready.motion))


def test_only_a_fresh_confirmed_surface_can_withhold_the_fast_path(causal_laboratory_frames, observed, monkeypatch):
    _,pairs=causal_laboratory_frames
    source=pairs[2]
    model=ScriptedInputs()
    event=OcclusionRiskEstimator(model,measured_surface=True).inspect(
        model.prepare_fast(source.previous.low,source.current.low),source.previous.high,source.current.high).event
    _,target,ready,_=observed
    publication=PublishedForecast(event,SESSION,0.,1.5)
    monkeypatch.setattr('hybrid_drive.experiments.forward_advisory._forecast_shadow_line',
                        lambda *_: (.5,'confirmed'))  # Even the strongest available step cannot reach a safe stop.
    options=dict(epoch_id=SESSION,occlusion_capture=target.current.high)
    decision=review_forecast(ready,publication,clock=lambda:2.5,require_viable_stop=True,**options)
    assert decision.disposition=='shadow_no_viable_path'
    assert decision.no_path_until_monotonic_s==pytest.approx(2.55)
    assert decision.shadow.baseline_margin_m<0. and decision.shadow.preference is None
    assert review_forecast(ready,publication,clock=lambda:2.5,**options).no_path_until_monotonic_s is None
    expired=review_forecast(ready,publication,clock=lambda:6.,require_viable_stop=True,**options)
    assert expired.disposition=='expired_wall_age' and expired.no_path_until_monotonic_s is None
    monkeypatch.setattr('hybrid_drive.experiments.forward_advisory._forecast_shadow_line',
                        lambda *_: (None,'fresh_surface_missing_or_ambiguous'))
    missing=review_forecast(ready,publication,clock=lambda:2.5,require_viable_stop=True,**options)
    assert missing.disposition=='fresh_surface_missing_or_ambiguous' and missing.no_path_until_monotonic_s is None


def test_fast_runs_on_fresh_plans_while_an_issued_surface_response_is_withheld(causal_laboratory_frames):
    _,pairs=causal_laboratory_frames
    source,middle,target=pairs[2],pairs[3],pairs[-1]
    now=[0.]
    session=LiveForwardSession(ScriptedInputs(),epoch_id=SESSION,shadow_mode='surface-viable',
                               surface_lab_delivery_lag_s=1.5,clock=lambda:now[0])

    def frame(pair):
        return session.advance(pair.previous.low,pair.current.low,pair.previous.high,pair.current.high,epoch_id=SESSION)

    try:
        first=frame(source)
        session._flight.work.result(timeout=5.)  # Ensure actual inference finished before moving either test clock.
        now[0]=1.7  # Wall time alone must not release it before the desired observation age.
        pending=frame(middle)
        assert pending.last_worker_status=='awaiting_capture_delivery' and pending.delivery is None
        assert pending.plan.candidates_hash!=first.plan.candidates_hash
        assert not pending.arbitration.slow.used
        now[0]=1.8
        applied=frame(target)
        assert applied.advisory is not None
        assert applied.delivery.result=='issued'
        assert applied.delivery.review_t_s-applied.delivery.source_t_s==1.5
        assert applied.delivery.source_plan_sha256==first.plan.candidates_hash!=applied.plan.candidates_hash
        assert applied.delivery.capture_to_completion_wall_s==0.
        assert applied.delivery.capture_to_review_wall_s==1.8
    finally:
        session.close()


def test_shadow_mode_cannot_be_mistaken_for_a_normal_car_config():
    with pytest.raises(ValueError,match="near-stereo prototype"):
        BenchFrameWorker(ScriptedInputs(),session=SESSION,rear_axle_in_actor_ue_m=REAR_AXLE_IN_ACTOR_UE_M,
                         pinhole_verified=True,limits=_LIMITS,reply_budget_s=1.,slow_budget_s=6.,
                         slow_mode="forward-shadow-lab")


def test_an_unknown_road_cell_between_future_poses_cannot_be_ignored(observed):
    world,target,ready,publication=observed
    known=ROAD.known.copy()
    # Inside the continuous footprint for both proposed slower paths, but
    # missed by the old first/center/last probes on the sampled poses.
    known[GRID.index(4.5,0.)]=False
    road=RoadEvidence(GRID,ROAD.drivable,ROAD.lane_divider,known)
    context=SimpleNamespace(**(vars(ready.forecast)|{'current_road':road}))
    result=review((world,target,replace(ready,forecast=context),publication))
    assert result.disposition=='shadow_no_supported_current_change'
    assert result.arbitration.selection.candidate_id=='maintain' and not result.arbitration.slow.used


def test_pixel_first_source_passes_only_the_measured_surface_to_the_bridge(causal_laboratory_frames, observed):
    _,pairs=causal_laboratory_frames
    source=pairs[2]
    model=ScriptedInputs()
    model.provides_screen_proposals=False
    model.observe_screen_proposals=lambda *_: pytest.fail('A measured screen must not borrow a box')
    ready=model.prepare_fast(source.previous.low,source.current.low)
    computation=OcclusionRiskEstimator(model,measured_surface=True).inspect(ready,source.previous.high,source.current.high)
    assert computation.disposition=='issued', computation
    event=computation.event
    assert isinstance(event,SurfaceOcclusionForecast)
    assert event.source_screen.center_xyz[0]==pytest.approx(24.75,abs=.35)
    prior,=model.hypotheses.boxes
    assert prior.object_id.startswith('stereo-screen-') and prior.size_wlh[1]==.05
    world,target,current,_=observed
    attached=PublishedForecast(event,SESSION,0.,.75)
    result=review((world,target,current,attached))
    # The next held step retains the stopping margin on this early capture.
    # A distant nominal waypoint crossing the boundary must not force a brake.
    assert result.disposition=='shadow_current_fast_within_envelope', result
    assert not result.arbitration.slow.used
    assert result.arbitration.selection.candidate_id=='maintain'
    displaced=replace(event,world_anchor=(event.world_anchor[0]+1.5,*event.world_anchor[1:]))
    invalid=review((world,target,current,replace(attached,event=displaced)))
    assert invalid.disposition=='fresh_surface_missing_or_ambiguous'
    assert invalid.arbitration.selection.candidate_id=='maintain' and not invalid.arbitration.slow.used


def test_sparse_range_conflict_cannot_fall_back_to_an_old_or_dense_screen(causal_laboratory_frames, observed, monkeypatch):
    _,pairs=causal_laboratory_frames
    source=pairs[2]
    model=ScriptedInputs()
    original=OcclusionRiskEstimator(model,measured_surface=True).inspect(
        model.prepare_fast(source.previous.low,source.current.low),source.previous.high,source.current.high)
    _,target,ready,_=observed
    assert isinstance(original.event,SurfaceOcclusionForecast)

    def competing(high,screen,anchor,*,source_rig_id):
        assert high is target.current.high and screen is original.event.source_screen
        assert source_rig_id==high.rig_id and anchor==original.event.world_anchor
        return SimpleNamespace(screen=None,disposition='competing_current_range')

    monkeypatch.setattr('hybrid_drive.experiments.sparse_screen_recheck.recheck_sparse_screen',competing)
    monkeypatch.setattr('hybrid_drive.experiments.forward_advisory._forecast_shadow_line',
                        lambda *_: pytest.fail('A competing current range must not borrow a dense result'))
    check=review_forecast(ready,PublishedForecast(original.event,SESSION,0.,1.5),epoch_id=SESSION,
                          clock=lambda:2.5,occlusion_capture=target.current.high,use_sparse_surface=True)
    assert check.disposition=='sparse_competing_current_range'
    assert not check.arbitration.slow.used and check.arbitration.selection.candidate_id=='maintain'


def test_held_command_does_not_inherit_clearance_from_a_nominal_jerk_ramp(observed):
    _,_,ready,_=observed
    actor=ForecastObject('edge-overlap',(0.,2.2,.9),(.56,.48,1.8),0.,(0.,-4.),.9)
    result=propose_from_forecast(ready.plan.snapshot_id,ready.current.ref_time_us,
        ready.plan.reference_pose,5.,(actor,),initial_acceleration_mps2=0.)
    c,=tuple(c for c in result.plan.candidates if c.candidate_id=='ease_off')
    nominal,=tuple(r for r in result.diagnostics if r.candidate_id=='ease_off')
    assert nominal.first_overlap_s is None
    assert not held_step_clear(c,ready.motion,(actor,))
    moved=replace(actor,center_xyz=(0.,12.,.9))
    assert held_step_clear(c,ready.motion,(moved,))


def test_disjoint_stereo_support_is_not_collapsed_by_nearby_world_coordinates():
    region=(slice(1,21),slice(1,21)),(slice(1,21),slice(28,48))
    x,y,z=np.zeros((23,50)),np.zeros((23,50)),np.zeros((23,50))
    selected=np.zeros_like(x,dtype=bool)
    for i,roi in enumerate(region):
        span,up=np.meshgrid(np.linspace(1.3+.7*i,2.9+.7*i,20),np.linspace(.55,2.6,20))
        x[roi]=20.1+.9*i
        y[roi]=span
        z[roi]=up
        selected[roi]=True
    snap=SimpleNamespace(content_sha256='0'*64,ref_time_us=2000000)
    detected=_fit_screens(snap,x,y,z,np.ones_like(x),selected)
    assert sorted(p.center_xyz[0] for p in detected)==pytest.approx([20.1,21.])
