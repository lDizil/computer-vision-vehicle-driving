from dataclasses import replace
import json
from math import cos, sin

import numpy as np
import pytest

from hybrid_drive.contracts.planning import Candidate, CandidateSet
from hybrid_drive.contracts.sensors import CameraSnapshot, SURROUND_ORDER, SurroundView
from hybrid_drive.contracts.trajectory import Pose2D, Trajectory
from hybrid_drive.experiments.curved_fast import TurnObservation, extend_scene, observe_turn
from hybrid_drive.fast.forecast_proposals import ForecastObject, propose_from_forecast
from hybrid_drive.fast.pairwise_road_rank import rank_paired_road_candidates
from hybrid_drive.fast.projected_future import render_projected_future
from hybrid_drive.fast.scene_fast_runtime import FastSceneResult
from hybrid_drive.fast.scene_payload import FastScene, RoadEvidence, SceneGrid
from hybrid_drive.geometry.camera import CameraCalibration
from hybrid_drive.slow.observed_contrast import build_observed_contrast, parse_observed_comment


def camera_snapshot(key='ref', time_us=1_000_000, pose=None, blank=False):
    yy,xx=np.indices((60,80))
    rgb=np.full((60,80,3),96,np.uint8) if blank else np.stack((64+xx,40+2*yy,xx+yy),axis=-1).astype(np.uint8)
    optical=np.array([[0.,-1.,0.,0.],[0.,0.,-1.,1.5],[1.,0.,0.,0.],[0.,0.,0.,1.]])
    intrinsics=((70.,0.,39.5),(0.,70.,29.5),(0.,0.,1.))
    views=tuple(SurroundView(direction,CameraCalibration(direction.value,80,60,intrinsics,optical),rgb)
                for direction in SURROUND_ORDER)
    return CameraSnapshot(key,time_us,np.eye(4) if pose is None else pose,None,views,rig_id='test-rig')


def scene(snapshot, poses=((0.,0.,0.),(3.,0.,0.)), actors=()):
    grid=SceneGrid(-4.,-12.,.5,80,48)
    road=RoadEvidence(grid,np.full((80,48),.8),np.full((80,48),.7),np.ones((80,48),bool))
    plan=CandidateSet('forecast',snapshot.snapshot_id,snapshot.ref_time_us/1e6,Pose2D(0.,0.,0.),tuple(
        Candidate(name,Trajectory([[x,y,a]],.5)) for name,(x,y,a) in zip(('keep','other'),poses,strict=True)))
    return FastScene(snapshot.snapshot_id,snapshot.content_sha256,snapshot.ref_time_us,actors,plan,road)


def test_future_view_has_source_pixels_only_on_supported_road():
    now=camera_snapshot()
    setup=scene(now)
    identity=render_projected_future(now,setup,'keep',0)
    shifted=render_projected_future(now,setup,'other',0)
    before,after=identity.views[0],shifted.views[0]
    assert len(identity.views)==6 and before.road_support.any()
    assert not before.road_support[:30].any()
    np.testing.assert_array_equal(before.rgb[before.road_support],now.views[0].rgb[before.road_support])
    assert np.count_nonzero(before.rgb[~before.road_support])==0
    assert np.array_equal(before.road_support,before.lane_support)
    assert shifted.plan_sha256==identity.plan_sha256==setup.plan.candidates_hash
    assert shifted.content_sha256!=identity.content_sha256
    assert after.road_support.any() and np.any(after.rgb[after.road_support]!=now.views[0].rgb[after.road_support])


def test_future_actor_is_projected_but_not_copied_as_road_pixels():
    now=camera_snapshot()
    actor=ForecastObject('walker',(8.,0.,1.),(1.,1.,2.),0.,(0.,3.),.9)
    fixture=scene(now,actors=(actor,))
    hypothesis=render_projected_future(now,fixture,'keep',0)
    view=hypothesis.views[0]
    box,=view.actors
    static=replace(fixture,boxes=(replace(actor,velocity_xy=(0.,0.)),))
    static_box,=render_projected_future(now,static,'keep',0).views[0].actors
    assert box.actor_id==static_box.actor_id=='walker'
    assert box.roi_xyxy[0]<static_box.roi_xyxy[0]
    left,top,right,bottom=box.roi_xyxy
    assert not view.road_support[top:bottom,left:right].any()
    assert not view.rgb[top:bottom,left:right].any()


def test_future_hypothesis_rejects_another_source_or_a_fictitious_candidate():
    now=camera_snapshot()
    setup=scene(now)
    with pytest.raises(ValueError,match='source observation'):
        render_projected_future(camera_snapshot(blank=True),setup,'keep',0)
    with pytest.raises(ValueError,match='actual candidate'):
        render_projected_future(now,setup,'invented',0)


def test_a_visual_comment_requires_both_observed_footprints_and_exact_bytes():
    previous=camera_snapshot('prev',500_000)
    current=camera_snapshot()
    plan=scene(current,poses=((8.,0.,0.),(8.,1.,.1))).plan
    contrast=build_observed_contrast(previous,current,plan,'keep','other')
    chosen=next(r for r in contrast.regions if r.observation=='current')
    claim={'contrast_sha256':contrast.content_sha256,'preference':'alternative','region_id':chosen.region_id,
           'explanation':'A visible strip near the right footprint.'}
    comment=parse_observed_comment(json.dumps(claim),contrast)
    assert comment.region_id==chosen.region_id and not hasattr(comment,'vetoed_candidate_ids')
    with pytest.raises(ValueError,match='current observed region'):
        parse_observed_comment(json.dumps(claim|{'region_id':'future:front:0'}),contrast)
    with pytest.raises(ValueError,match='exact captured'):
        parse_observed_comment(json.dumps(claim|{'contrast_sha256':'0'*64}),contrast)
    blank=camera_snapshot(blank=True)
    empty=build_observed_contrast(camera_snapshot('prev',500_000,blank=True),blank,plan,'keep','other')
    assert not empty.regions
    with pytest.raises(ValueError,match='current observed region'):
        parse_observed_comment(json.dumps(claim|{'contrast_sha256':empty.content_sha256}),empty)


def test_arc_uses_only_the_measured_heading_and_still_preserves_original_candidates():
    current=camera_snapshot()
    k,delta=.1,.25
    previous_pose=np.array([[cos(delta),sin(delta),0.,-sin(delta)/k],[-sin(delta),cos(delta),0.,(1-cos(delta))/k],
                            [0.,0.,1.,0.],[0.,0.,0.,1.]])
    previous=camera_snapshot('prev',500_000,previous_pose)
    turn=observe_turn(previous,current)
    assert turn.curvature_m_inv==pytest.approx(k)
    base=propose_from_forecast(current.snapshot_id,current.ref_time_us,Pose2D(0.,0.,0.),5.,())
    geometry=replace(scene(current),plan=base.plan)
    ranks=rank_paired_road_candidates(base.plan.candidates,{c.candidate_id:True for c in base.plan.candidates},
            geometry.road.drivable,geometry.road.known,geometry.road.grid,offroad_threshold=.4,onroad_threshold=.6)
    original=FastSceneResult(geometry,base,ranks)
    expanded=extend_scene(original,turn,.5)
    original_by_id={c.candidate_id:c for c in geometry.plan.candidates}
    candidates={c.candidate_id:c for c in expanded.scene.plan.candidates}
    assert len(candidates)==8 and all(candidates[key] is old for key,old in original_by_id.items())
    x,y,a=candidates['turn-maintain'].trajectory.poses[-1]
    assert x==pytest.approx(sin(1.25)/k) and y==pytest.approx((1-cos(1.25))/k) and a==pytest.approx(1.25)
    assert observe_turn(camera_snapshot('old',900_000),current) is None
    bad=previous_pose.copy()
    bad[1,3]=-5.
    assert observe_turn(camera_snapshot('old',500_000,bad),current) is None


def test_new_candidates_do_not_erase_a_between_samples_contact():
    current=camera_snapshot()
    crossing=ForecastObject('crossing',(2.4,-2.6,.8),(.4,.5,1.4),0.,(0.,10.4),.9)
    base=propose_from_forecast(current.snapshot_id,current.ref_time_us,Pose2D(0.,0.,0.),5.,(crossing,))
    geometry=replace(scene(current,actors=(crossing,)),plan=base.plan)
    ranks=rank_paired_road_candidates(base.plan.candidates,{d.candidate_id:d.first_overlap_s is None for d in base.diagnostics},
        geometry.road.drivable,geometry.road.known,geometry.road.grid,offroad_threshold=.4,onroad_threshold=.6)
    extended=extend_scene(FastSceneResult(geometry,base,ranks),TurnObservation(.1,.5,2.4,.24),.5)
    before={d.candidate_id:d for d in base.diagnostics}
    after={d.candidate_id:d for d in extended.base.diagnostics}
    assert before['maintain'].first_overlap_s==.25
    assert after['turn-maintain'].first_overlap_s is not None
    assert {name:after[name] for name in before}==before
