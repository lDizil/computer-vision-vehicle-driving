import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pytest

from carla_adapter import SensorHistory, _build_rig
from carla_frame_supervisor import FrameSupervisor
from carla_live_worker import BenchFrameWorker
from carla_wire import CAMERA_PROFILES, resolve_reply
from reactive_wire_world import REAR_AXLE_IN_ACTOR_UE_M, ReactiveWireWorld, _describe
from stereo_restart_fixture import SceneDouble, friendly, pedestrian_in_peer
from hybrid_drive.experiments.stop_resume import _strip_centres, stereo_ground_agreement
from hybrid_drive.safety.kinematics import KinematicLimits


SESSION='stereo.restart.test'
AXLE=REAR_AXLE_IN_ACTOR_UE_M
BENCH=Path(__file__).parent.resolve()


@pytest.fixture(scope='module',autouse=True)
def small_image_workers():
    prior=cv2.getNumThreads()
    cv2.setNumThreads(1)
    yield
    cv2.setNumThreads(prior)


def stopped_world(profile,*,textured=True,pedestrian=False):
    mode='pedestrian-crossing' if pedestrian else 'free-corridor'
    world=ReactiveWireWorld(mode,session=SESSION,camera_profile=profile,textured_ground=textured)
    # This is a separate explicit standstill fixture, not the 8m/s route.
    world._ego.speed_mps=0.
    world._ego.x_m=7.0  # prechecked textured stretch from the stopped optical probe
    if pedestrian:
        world._ego.x_m=9.39
        world._pedestrian_y_m=0.
    return world


@pytest.mark.parametrize(('profile','textured','pedestrian','supports'),[
    ('stock',True,False,False),
    ('near_stereo',True,False,True),
    ('near_stereo',False,False,False),
    ('near_stereo',True,True,False),
])
def test_stereo_rejects_blind_uniform_and_occluded_surface(profile,textured,pedestrian,supports):
    world=stopped_world(profile,textured=textured,pedestrian=pedestrian)
    history=SensorHistory(session=SESSION,rear_axle_in_actor_ue_m=AXLE,pinhole_verified=True,camera_profile=profile)
    capture=history.accept(world.observe()).current
    planned=SceneDouble().prepare_fast(capture.low,capture.low)
    creep=next(c.trajectory for c in planned.plan.candidates if c.candidate_id=='ease_forward')
    assert stereo_ground_agreement(capture.high,_strip_centres(creep.poses[-1,0]+.12)) is supports


def test_stock_geometry_identity_and_stereo_geometry_do_not_alias():
    assert CAMERA_PROFILES==('stock','near_stereo')
    original,old=_build_rig(AXLE)
    stock,new=_build_rig(AXLE,'stock')
    stereo,changed=_build_rig(AXLE,'near_stereo')
    assert original==stock!=stereo
    for i,(before,again,altered) in enumerate(zip(old,new,changed,strict=True)):
        np.testing.assert_array_equal(before.ego_to_camera,again.ego_to_camera)
        np.testing.assert_array_equal(before.intrinsic,again.intrinsic)
        assert np.array_equal(before.intrinsic,altered.intrinsic)==(i not in (1,2))


def make_worker(model, *, profile='near_stereo', enabled=True):
    return BenchFrameWorker(model,session=SESSION,rear_axle_in_actor_ue_m=AXLE,pinhole_verified=True,
                            limits=KinematicLimits(.5,20.,8.,20.),reply_budget_s=2.,slow_budget_s=1.,
                            same_frame_wait_s=.5, paused_simulator=True,camera_profile=profile,stereo_restart=enabled)


@pytest.mark.parametrize(('provider','reason'),[
    (pedestrian_in_peer,'independent_forecast_conflicts'),
    (lambda:SceneDouble(known=False),'unobserved_or_unsupported_road'),
    (lambda:SceneDouble(status='unsupported_temporal_interval'),'independent_observation_unavailable'),
    (SceneDouble,'independent_observation_unavailable'),
    (lambda:friendly(rejected={'unobserved_predecessor_id':1}),'unlocalized_independent_detections'),
])
def test_current_independent_obstruction_or_missing_measurement_keeps_brake(provider,reason):
    world=stopped_world('near_stereo')
    with make_worker(provider()) as worker:
        p0=world.observe()
        assert world.apply_reply(p0,worker.handle(p0))==10
        p1=world.observe()
        answer=worker.handle(p1)
        assert answer.control==(0.,0.,1.) and answer.lease is None
        assert worker.last_frame_trace['resume_status']==reason


def test_expired_restart_at_the_receiver_retains_same_frame_brake():
    world=stopped_world('near_stereo')
    with make_worker(friendly()) as worker:
        initial=world.observe()
        world.apply_reply(initial,worker.handle(initial))
        p=world.observe()
        candidate=worker.handle(p)
        assert candidate.status=='candidate' and candidate.lease is not None, worker.last_frame_trace
        assert worker.last_frame_trace['resume_status']=='restart_certified'
        assert candidate.control[1]>0.
        expiry=candidate.lease.expires_s
        retired=resolve_reply(p.stamp,p.sha256,candidate,received_s=expiry,deadline_s=expiry+1.)
        assert retired.status=='no_decision' and retired.control==(0.,0.,1.)


def test_one_confirmed_restart_changes_the_next_physical_observation():
    # The backend scripts geometry and independently seen boxes. It cannot
    # script the stereo witness, wire command or subsequent physical state.
    world=stopped_world('near_stereo')
    argv=[sys.executable,'-B','-u',str(BENCH/'carla_live_worker.py'),
          '--factory','stereo_restart_fixture:friendly','--session',SESSION,
          '--rear-axle-in-actor-ue-m',*map(str,AXLE),'--pinhole-verified',
          '--camera-profile','near_stereo','--stereo-restart','--paused-simulator','--same-frame-wait-s','.6',
          '--reply-budget-s','2.','--slow-budget-s','1.']
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(BENCH),str(BENCH.parents[1]/'src'))))
    with FrameSupervisor(argv,env=env) as supervisor:
        p=world.observe()
        warmup=supervisor.exchange(p,deadline_s=time.monotonic()+12.)
        assert warmup.status=='no_decision'
        world.apply_reply(p,warmup)
        active=world.observe()
        reply=supervisor.exchange(active,deadline_s=time.monotonic()+2.)
        assert reply.status=='candidate' and reply.lease is not None
        now=_describe(active)
        world.apply_reply(active,reply)
        nxt=_describe(world.observe())
    assert nxt['sim_us']==now['sim_us']+500_000
    assert nxt['pose_xyz_rpy_ue'][0]>now['pose_xyz_rpy_ue'][0]
    assert all(nxt['camera_sha256'][name]!=sha for name,sha in now['camera_sha256'].items())


def test_restart_rejects_mixed_detector_pixels_even_with_the_same_calibration():
    from hybrid_drive.contracts.sensors import CameraSnapshot, SurroundView
    from hybrid_drive.experiments.live_timed_session import LiveObjectTimeSession

    world=stopped_world('near_stereo')
    history=SensorHistory(session=SESSION,rear_axle_in_actor_ue_m=AXLE,pinhole_verified=True,camera_profile='near_stereo')
    packet=world.observe()
    a=history.accept(packet).current
    from carla_wire import stop_reply
    world.apply_reply(packet,stop_reply(packet.stamp,packet.sha256,'no_decision'))
    b=history.accept(world.observe()).current
    high=b.high
    views=list(high.views)
    source=views[-1]
    changed=source.rgb.copy()
    changed[:,:100]=0  # one different rear-camera exposure, stereo pair intact
    views[-1]=SurroundView(source.direction,source.calibration,changed,capture_us=source.capture_us)
    mixed=CameraSnapshot(high.snapshot_id,high.ref_time_us,high.ego_to_world,high.motion,views,rig_id=high.rig_id)
    session=LiveObjectTimeSession(friendly(),slow_budget_s=1.,stereo_restart=True)
    try:
        decision=session.advance(a.low,b.low,a.high,mixed)
        assert decision.resume_status=='rgb_source_mismatch'
        assert decision.arbitration is None
        assert session._flight is None
    finally:
        session.close()
