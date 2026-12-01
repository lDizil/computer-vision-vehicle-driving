from types import SimpleNamespace

import numpy as np
import pytest

from hybrid_drive.contracts.motion import EgoMotion
from hybrid_drive.contracts.planning import Candidate
from hybrid_drive.contracts.trajectory import Trajectory
from hybrid_drive.experiments.active_step_visibility import (
    StepEnvelope, _rectify_oblique, bounded_step_envelope, reach_samples, summarize_point_visibility,
)
from hybrid_drive.experiments.pace_visibility import _BLOCKED, _BOUNDARY_RETURN, _LOOK_THROUGH, _UNSUPPORTED
from hybrid_drive.geometry.camera import CameraCalibration


def test_motion_before_a_delayed_command_counts_in_the_stop_distance():
    hold = Candidate('coast',Trajectory([[x,0.,0.] for x in (.5,1.,1.5,2.,2.5)],.5))
    moving = bounded_step_envelope(hold,EgoMotion(1.,0.,1.,0.))
    # 0.625 m before issue, .75 m held, then 1.5^2/(2*6) m with watchdog braking.
    assert moving.travel_m==pytest.approx(1.5625)
    assert moving.time_from_capture_s==pytest.approx(1.25)

    zero = Candidate('block',Trajectory([[0.,0.,0.]]*5,.5))
    assert bounded_step_envelope(zero,EgoMotion(0.,0.,0.,0.)) is None
    assert bounded_step_envelope(hold,EgoMotion(3.,0.,0.,0.)) is None
    with pytest.raises(ValueError,match='physics envelope'):
        StepEnvelope(100.,1.5)


def test_creep_from_rest_checks_the_new_nose_and_possible_longitudinal_ingress():
    front,ingress = reach_samples(StepEnvelope(.04,1.))
    assert np.unique(front[:,0])==pytest.approx([3.52])
    assert np.any((ingress[:,0]>5.)&(abs(ingress[:,1])<.9))
    assert np.any((ingress[:,0]<3.)&(abs(ingress[:,1])>1.))
    assert not np.any((ingress[:,0]<3.5)&(abs(ingress[:,1])<.95))


def test_oblique_baseline_changes_projection_axes_without_moving_camera_centres():
    pytest.importorskip('cv2')
    opt = np.array(((0.,-1.,0.),(0.,0.,-1.),(1.,0.,0.)))
    pinhole = np.array(((70.,0.,100.),(0.,70.,60.),(0.,0.,1.)))
    origins = np.array(((.5,.8,1.55),(1.2,0.,1.65)))
    cams=[]
    for i,origin in enumerate(origins):
        transform=np.eye(4)
        transform[:3,:3]=opt
        transform[:3,3]=-opt@origin
        cams.append(CameraCalibration(f'camera-{i}',200,120,pinhole,transform))
    rig=_rectify_oblique(*cams)
    assert rig is not None
    np.testing.assert_allclose(rig.basis.T@rig.basis,np.eye(3),atol=1.e-10)
    np.testing.assert_allclose(np.asarray(rig.origin)-origins[1]@rig.basis,(0.,rig.baseline,0.),atol=1.e-10)
    assert _rectify_oblique(*reversed(cams)) is None  # The left/right order carries a signed baseline.


def test_extra_baselines_never_clear_a_nearer_return_or_count_focal_scales_as_votes():
    snapshot=SimpleNamespace(content_sha256='example',ref_time_us=1_000_000)

    def field(*values,stamp_us=snapshot.ref_time_us):
        return SimpleNamespace(classify=lambda _:np.asarray(values,dtype=np.uint8),
                               capture_sha256=snapshot.content_sha256,frame_time_us=stamp_us)

    a = field(_BOUNDARY_RETURN,_UNSUPPORTED,_LOOK_THROUGH,_LOOK_THROUGH,_UNSUPPORTED)
    b = field(_UNSUPPORTED,_UNSUPPORTED,_LOOK_THROUGH,_UNSUPPORTED,_UNSUPPORTED)
    c = field(_LOOK_THROUGH,_LOOK_THROUGH,_BLOCKED,_LOOK_THROUGH,_UNSUPPORTED)
    extra=SimpleNamespace(camera_names=('CAM_L0','CAM_F0'),rays=c,classify=c.classify)
    points=np.zeros((5,3))
    info = summarize_point_visibility(points,(a,b),(extra,),snapshot=snapshot)
    assert info['single_baseline'].matched_beyond==2
    assert info['combined'].matched_beyond==2
    assert info['combined'].nearer_match==1
    assert info['combined'].unresolved==2
    assert info['sampled_through_two_baselines']==1
    assert info['existing_negative_overridden']==0
    with pytest.raises(ValueError,match='appear once'):
        summarize_point_visibility(points,(a,b),(extra,extra),snapshot=snapshot)
    with pytest.raises(ValueError,match='same current observation'):
        summarize_point_visibility(points,(field(stamp_us=0),),(),snapshot=snapshot)
