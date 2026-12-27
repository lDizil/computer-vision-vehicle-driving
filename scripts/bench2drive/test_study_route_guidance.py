"""Deterministic bicycle fixture; deliberately no claim about CARLA calibration."""

from dataclasses import dataclass
from math import cos, degrees, hypot, pi, sin, tan
from types import SimpleNamespace

import numpy as np
import pytest

from carla_adapter import _longitudinal_command, _longitudinal_effort
from carla_route_plan import GpsRoutePlan
from carla_steering import SimulatorSteeringProfile, request_steering
from carla_wire import FrameStamp, NavFix
from hybrid_drive.contracts.motion import EgoMotion
from hybrid_drive.contracts.trajectory import Pose2D
from hybrid_drive.experiments.hybrid_replay import _BRAKING, _LIMITS
from hybrid_drive.experiments.route_guidance import guide_prepared
from hybrid_drive.fast.forecast_proposals import propose_from_forecast
from hybrid_drive.fast.pairwise_road_rank import rank_paired_road_candidates
from hybrid_drive.fast.scene_fast_runtime import FastSceneResult
from hybrid_drive.fast.scene_payload import FastScene, RoadEvidence, SceneGrid
from hybrid_drive.safety.arbiter import SafetyArbiter
from reactive_wire_world import ReactiveWireWorld, _Vehicle


@dataclass(frozen=True)
class _Ready:
    plan: object
    motion: EgoMotion
    current: object
    forecast: FastSceneResult


def _ready(ego, tick, road):
    motion = EgoMotion(ego.speed_mps,0.,ego.ax_mps2,-ego.ay_mps2)
    pose = Pose2D(ego.x_m,-ego.y_m,-ego.yaw_rad)
    key, us = f'fixture-{tick}', tick*50_000
    base = propose_from_forecast(key,us,pose,ego.speed_mps,(),initial_acceleration_mps2=ego.ax_mps2)
    scene = FastScene(key,'f'*64,us,(),base.plan,road)
    order = rank_paired_road_candidates(base.plan.candidates,{c.candidate_id:True for c in base.plan.candidates},
                                       road.drivable,road.known,road.grid,offroad_threshold=.5,onroad_threshold=.7)
    return _Ready(base.plan,motion,SimpleNamespace(motion=motion),FastSceneResult(scene,base,order,road,.7))


def _command(choice, motion, calibration):
    if choice.candidate_id is not None:
        direct = _longitudinal_command(choice.trajectory,motion,None)
        if direct is not None:
            return direct
        curve = request_steering(choice.trajectory,motion,calibration,allow_calibrated_zero_speed=True)
        if curve is not None:
            effort = _longitudinal_effort(curve.first_interval_arc_m,motion,.5,None)
            if effort is not None:
                return (curve.ue_steer,*effort)
    return (0.,0.,1.)


def test_global_plan_never_requests_pace_above_the_calibrated_ceiling():
    path = [({'lat': 0., 'lon': float(x), 'z': 0.}, None) for x in range(20)]
    route = GpsRoutePlan(path, max_pace_mps=4.65)
    fix = NavFix(FrameStamp('fixture',0,0), (0.,0.,0.,0.,0.,0.), (0.,0.,0.,0.))
    assert route.preview(fix,lambda gps:(gps[1],gps[0],gps[2])).approach_speed_mps == 4.65


@pytest.mark.parametrize('direction,start_speed', [(1,0.),(-1,6.)])
def test_closed_loop_turn_approach_and_finish_on_the_same_controller(direction,start_speed):
    path=[(float(x),0.) for x in range(19)]
    path.extend((18.+10*sin(i*pi/40), -direction*10*(1-cos(i*pi/40))) for i in range(1,21))
    path.extend((28.,-direction*(10.+i)) for i in range(1,16))
    route=GpsRoutePlan([({'lat':y,'lon':x,'z':0.},None) for x,y in path])
    world=SimpleNamespace(_ego=_Vehicle(speed_mps=start_speed))
    grid=SceneGrid(-5.,-20.,1.,45,40)
    p=np.ones((grid.rows,grid.cols))
    road=RoadEvidence(grid,p,p*0,p.astype(bool))
    calibration = SimulatorSteeringProfile(2.9,.55,0.,10.)
    arbiter = SafetyArbiter(_LIMITS,_BRAKING)
    steering_seen, brake_on_approach = False, False
    for tick in range(380):
        ego=world._ego
        if hypot(ego.x_m-path[-1][0],ego.y_m-path[-1][1])<=1.:
            break
        fix=NavFix(FrameStamp('fixture',tick,tick*50_000),(ego.x_m,ego.y_m,0.,0.,0.,degrees(ego.yaw_rad)),
                   (ego.speed_mps,0.,ego.ax_mps2,ego.ay_mps2))
        intent=route.preview(fix,lambda gps:(gps[1],gps[0],gps[2]))
        ready=guide_prepared(_ready(ego,tick,road),intent)
        choice=arbiter.decide(ready.plan,ready.motion,now_monotonic_s=1.,now_sim_s=tick*.05).selection
        steer, throttle, brake = _command(choice,ready.motion,calibration)
        steering_seen |= direction*steer < -.15
        brake_on_approach |= ego.x_m<18. and brake>0.
        ReactiveWireWorld._integrate(world,2.*throttle-6.*brake,tan(steer*calibration.max_wheel_angle_rad)/calibration.wheelbase_m)
        assert min(hypot(ego.x_m-x,ego.y_m-y) for x,y in path) < 1.25
    else:
        pytest.fail('Route did not reach the 1 m positional tolerance by the deadline')
    assert steering_seen and (start_speed == 0. or brake_on_approach)
