from dataclasses import replace

import numpy as np
import pytest
from types import SimpleNamespace

from hybrid_drive.contracts.planning import Candidate
from hybrid_drive.contracts.sensors import CameraSnapshot, SurroundView

from hybrid_drive.experiments.camera_reobservation import _project, reobserve_actor
from hybrid_drive.experiments.forward_advisory import review_forecast
from hybrid_drive.experiments.hybrid_replay import _BRAKING, _LIMITS
from hybrid_drive.geometry.camera import CameraCalibration
from hybrid_drive.safety.arbiter import SafetyArbiter
from hybrid_drive.experiments.metric_region_support import (
    IndependentMetricPair, MetricFrameLease, OpticalDepthFrame, ProposalBatch, associate_metric_pair, surface_support,
)
from test_forward_advisory import EPOCH, trajectory, visual_warning, textured_crossing_frame, with_boxes


def flat_face(frame, actor, *, shift=0.):
    camera = frame.views[0].calibration
    # In the fixture the front camera optical-Z is exactly ego-X and has
    # zero ego-X translation; this actor's face is perpendicular to it.
    distance = actor.center_xyz[0] - actor.size_wlh[1] / 2 + shift
    return OpticalDepthFrame(frame, camera.name, np.full((camera.height, camera.width), distance,dtype=np.float32),model_sha256="b"*64)


def lease_for(history,pair,*times):
    return MetricFrameLease(pair,*times,history[-2].content_sha256,history[-1].content_sha256)


@pytest.fixture
def independent_metric(visual_warning):
    ready, pub, history, target = visual_warning
    prev, older_actor=textured_crossing_frame(3.)
    cur=history[-1]
    proposals=ProposalBatch(prev,cur,"c"*64,(target,))
    measured=IndependentMetricPair(flat_face(prev,older_actor),flat_face(cur,target),proposals,proposals.content_sha256)
    actual_plan = with_boxes(ready,())  # nobody in Fast sees this object.
    return actual_plan,pub,history,measured


def test_optical_z_is_a_face_measurement_not_a_cuboid_center(visual_warning):
    _,_,history,actor=visual_warning
    f=history[-1]
    cal=f.views[0].calibration
    roi=_project(actor,cal)
    depth=flat_face(f,actor)
    assert not depth.metres_z.flags.writeable
    evidence=surface_support(depth,roi,actor)
    assert evidence.supported and evidence.supported_fraction==1.
    assert evidence.z_p10_p50_p90_m[1]==pytest.approx(actor.center_xyz[0]-actor.size_wlh[1]/2)
    assert not surface_support(flat_face(f,actor,shift=-2.),roi,actor).supported
    shifted=replace(actor,center_xyz=(actor.center_xyz[0],actor.center_xyz[1]+4.,actor.center_xyz[2]))
    assert not surface_support(depth,roi,shifted).supported


def test_two_fresh_depth_frames_can_nominate_a_path_when_fast_misses_object(independent_metric):
    ready,pub,history,pair=independent_metric
    binding=lease_for(history,pair,3.4,3.45,3.8)
    report=review_forecast(ready,pub,epoch_id=EPOCH,clock=lambda:3.5,camera_history=history,metric_lease=binding)
    assert report.metric.status=='two_frame_metric_support'
    assert report.disposition=='applied_fresh_forecast'
    assert report.arbitration.selection.candidate_id=='brake'
    assert report.arbitration.slow.applied_result.candidates_hash==ready.plan.candidates_hash
    assert ready.forecast.scene.boxes==()


@pytest.mark.parametrize(('case','expected'), [
    ('pending','metric_result_pending'),
    ('late','metric_result_expired'),
    ('no_wall_lead','metric_result_expired'),
    ('during_comparison','metric_result_expired'),
    ('old_photometry','current_track_missing_or_ambiguous'),
    ('ambiguous','current_track_missing_or_ambiguous'),
])
def test_metric_evidence_cannot_extend_the_active_frame(independent_metric,case,expected):
    ready,pub,history,pair=independent_metric
    observed=(3.5,3.5,3.5)
    times=(3.4,3.45,3.8)
    if case=='pending':
        times=(3.4,3.6,3.8)
    elif case=='late':
        times=(3.4,3.45,3.49)
    elif case=='no_wall_lead':
        times=(2.6,3.45,3.8)
    elif case=='during_comparison':
        observed=(3.5,3.81)
    elif case=='old_photometry':
        old=pair.previous.capture
        pair=replace(pair,previous=OpticalDepthFrame(old,pair.previous.camera_name,
                                                      np.full_like(pair.previous.metres_z,np.nan),model_sha256="b"*64))
    elif case=='ambiguous':
        old=pair.proposals
        changed=replace(old,boxes=(*old.boxes,replace(old.boxes[0],object_id='competing')))
        pair=replace(pair,proposals=changed,proposal_receipt_sha256=changed.content_sha256)
    lease=lease_for(history,pair,*times)
    answer=review_forecast(ready,pub,epoch_id=EPOCH,camera_history=history,metric_lease=lease,
                           clock=iter(observed).__next__)
    assert answer.disposition==expected and answer.arbitration.selection.candidate_id=='maintain'
    assert not answer.arbitration.slow.used


def test_cannot_swap_out_the_native_frame_behind_a_metric_proposal(independent_metric):
    _,pub,history,pair=independent_metric
    with pytest.raises(ValueError,match='another image'):
        replace(pair,proposals=replace(pair.proposals,boxes=()))
    trace=reobserve_actor(pub.event.source_region,pub.event.source_capture_sha256,
                         history[-1],pub.event.track.size_wlh,history,())
    assert associate_metric_pair(pair,trace,(*history[:-2],history[-3],history[-1]),
                                 pub.event.source_region.camera_name).status=='depth_frame_mismatch'



def test_metric_lease_cannot_be_submitted_for_other_fast_pixels(independent_metric):
    ready,pub,history,pair=independent_metric
    wrong=replace(lease_for(history,pair,3.4,3.45,3.8),previous_canonical_sha256="d"*64)
    answer=review_forecast(ready,pub,epoch_id=EPOCH,clock=lambda:3.5,
                           camera_history=history,metric_lease=wrong)
    assert answer.disposition=='metric_history_mismatch' and not answer.arbitration.slow.used


def test_metric_support_cannot_just_postpone_the_same_contact(independent_metric):
    ready,pub,history,pair=independent_metric
    # Easing clears the advertised t+1.5 sample but hits the same object later.
    ease=Candidate("ease_off",trajectory(4.,1.2))
    plan=replace(ready.plan,candidates=(ready.plan.candidates[0],ease))
    road=ready.forecast.paired_road
    road.assessments["ease_off"]=road.assessments["brake"]
    ready=replace(ready,plan=plan,forecast=SimpleNamespace(scene=replace(ready.forecast.scene,plan=plan),paired_road=road))
    short=replace(pub,event=replace(pub.event,risk_end_s=15.15))
    answer=review_forecast(ready,short,epoch_id=EPOCH,clock=lambda:3.5,
                           camera_history=history,metric_lease=lease_for(history,pair,3.4,3.45,3.8))
    assert answer.disposition=='no_supported_fresh_change' and not answer.arbitration.slow.used
    assert answer.metric.status=='two_frame_metric_support'


def test_public_slow_request_deadline_cannot_exceed_metric_lease(independent_metric):
    ready,pub,history,pair=independent_metric
    answer=review_forecast(ready,pub,epoch_id=EPOCH,clock=lambda:3.5,camera_history=history,
                           metric_lease=lease_for(history,pair,3.4,3.45,3.51))
    assert answer.disposition=='applied_fresh_forecast'
    assert answer.arbitration.slow.request.deadline_monotonic_s<3.51
    replayed=SafetyArbiter(_LIMITS,_BRAKING).decide(
        ready.plan,ready.motion,now_monotonic_s=3.51,now_sim_s=ready.plan.t_ref_s,
        request=answer.arbitration.slow.request,result=answer.arbitration.slow.applied_result,
        received_at_monotonic_s=3.5,
    )
    assert not replayed.slow.used


def test_same_raster_requires_exact_pixels_and_the_real_clip_plane(independent_metric):
    ready,pub,history,pair=independent_metric
    current=history[-1]
    view=current.views[0]
    rgb=view.rgb.copy()
    rgb[0,0]^=1
    alternative=SurroundView(view.direction,view.calibration,rgb,capture_us=view.capture_us)
    tampered=CameraSnapshot(current.snapshot_id,current.ref_time_us,current.ego_to_world,current.motion,
                            (alternative,*current.views[1:]),rig_id=current.rig_id,max_skew_us=0)
    changed=replace(pair,current=OpticalDepthFrame(tampered,view.calibration.name,pair.current.metres_z,
                                                   model_sha256=pair.current.model_sha256))
    bad=review_forecast(ready,pub,epoch_id=EPOCH,clock=lambda:3.5,camera_history=history,
                        metric_lease=lease_for(history,changed,3.4,3.45,3.8))
    assert bad.metric.status=='depth_pixels_mismatch' and not bad.arbitration.slow.used

    cal=view.calibration
    far=CameraCalibration(cal.name,cal.width,cal.height,cal.intrinsic,cal.ego_to_camera,near_m=100.)
    changed_view=SurroundView(view.direction,far,view.rgb,capture_us=view.capture_us)
    clipped=CameraSnapshot(current.snapshot_id,current.ref_time_us,current.ego_to_world,current.motion,
                           (changed_view,*current.views[1:]),rig_id=current.rig_id,max_skew_us=0)
    depth=OpticalDepthFrame(clipped,far.name,pair.current.metres_z,model_sha256=pair.current.model_sha256)
    actor,=pair.proposals.boxes
    assert not surface_support(depth,_project(actor,cal),actor).supported
