"""Pure-Python synthetic bicycle and sensor transport; no CARLA call or road model."""

from io import BytesIO
import json
from math import atan, atan2, cos, degrees, exp, hypot, log, pi, radians, sin, tan

import numpy as np

from carla_adapter import BoundDecision, SensorHistory, translate_control
from carla_navfix import GPS, IMU, SPEED, PlanarNavFixProducer
from carla_steering import SimulatorSteeringProfile
from carla_wire import CAMERA_NAMES, CAMERA_SHAPE, pack_sensors, read_reply, resolve_reply, write_reply
from hybrid_drive.contracts.planning import Candidate, CandidateSet
from hybrid_drive.contracts.trajectory import Pose2D, Trajectory
from hybrid_drive.safety.arbiter import SafetyArbiter
from hybrid_drive.safety.fallback import BrakingConfig
from hybrid_drive.safety.kinematics import KinematicLimits


STAND_SPEED = 4.
DT = .05
TICKS = 31
FIRST_FRAME = 9000
K_LEFT = .06
AXLE = (-1.35, 0., -.2)
PROFILE = SimulatorSteeringProfile(2.8, .55, 1., 9.)
LIMITS = KinematicLimits(.5, 20., 8., 50.)


def advance_ue(state, control):
    x, y, yaw, speed = state
    u, throttle, brake = control
    acceleration = 2*throttle - 6*brake
    distance = speed*DT + .5*acceleration*DT**2
    next_speed = speed + DT*acceleration
    curvature = tan(PROFILE.max_wheel_angle_rad*u)/PROFILE.wheelbase_m
    angle = distance*curvature
    chord = distance if angle == 0. else 2*sin(angle/2.)/curvature
    return (x + chord*cos(yaw+angle/2.), y + chord*sin(yaw+angle/2.), yaw + angle, next_speed)


def sensors_from_plant(frame, state):
    x, y, yaw, velocity = state
    phi0 = radians(42.)
    scale = 6378137.*cos(phi0)
    longitude = 28. + degrees(x/scale)
    latitude = degrees(2*atan(exp(log(tan(pi/4+phi0/2)) - y/scale)) - pi/2)
    compass = (yaw + pi/2) % (2*pi)
    return {GPS: (frame, np.array([latitude, longitude, 12.], dtype=np.float64)),
            IMU: (frame, np.array([0.,0.,9.81,0.,0.,0.,compass], dtype=np.float64)),
            SPEED: (frame, {'speed': np.float64(velocity)})}


def planted_pose(position_s, curvature):
    distance = STAND_SPEED*position_s
    if curvature == 0.:
        return STAND_SPEED*DT + distance, 0., 0.
    angle = curvature*distance
    return STAND_SPEED*DT + sin(angle)/curvature, (1.-cos(angle))/curvature, angle


def run_episode(steer):
    session = 'stand.turn' if steer else 'stand.straight'
    history = SensorHistory(session=session, rear_axle_in_actor_ue_m=AXLE, pinhole_verified=True)
    navigation = PlanarNavFixProducer(session=session, rear_axle_in_actor_ue_m=AXLE, planar_verified=True)
    arbiter = SafetyArbiter(LIMITS, BrakingConfig(4.,4.))
    state = (0.,0.,0.,STAND_SPEED)
    control = (0.,0.,0.)
    report = []
    for tick in range(TICKS+1):
        frame, time = FIRST_FRAME+tick, tick*DT
        nav = navigation.update(sensors_from_plant(frame, state), frame=frame, game_time_s=time)
        if tick == 0:
            assert nav.fix is None and nav.reason == 'warming_up'
        else:
            assert nav.fix is not None, nav.reason
            if tick % 5 == 1:
                # Synthetic camera bytes, no perception. The next NavFix is
                # recomputed from the plant after applying the previous command.
                pixels = np.full(CAMERA_SHAPE, tick, dtype=np.uint8)
                raw = pack_sensors({name:(frame,pixels) for name in CAMERA_NAMES}, session=session, frame=frame,
                                   game_time_s=time, navigation=nav.fix)
                paired = history.accept(raw)
                capture = paired.current
                observed = capture.low.ego_to_world
                ref = Pose2D(float(observed[0,3]), float(observed[1,3]),
                             atan2(observed[1,0], observed[0,0]))
                if tick >= 11:
                    assert paired.previous is not None and paired.previous.stamp.frame == frame-10
                before = control
                if tick < TICKS:
                    k = K_LEFT if steer else 0.
                    future = [planted_pose(time-DT+.5*i, k) for i in range(1,6)]
                    trajectory = Trajectory.from_world_poses(future,ref,.5)
                    expected = CandidateSet('stand-plan', capture.low.snapshot_id, capture.stamp.sim_us/1e6,
                                            ref,(Candidate('planted-curve' if steer else 'straight',trajectory),))
                    opened = 10.+time
                    decision = arbiter.decide(expected,capture.low.motion,now_monotonic_s=opened+.02,
                                             now_sim_s=expected.t_ref_s)
                    reply = translate_control(capture,expected,BoundDecision.for_frame(capture,decision),
                                              opened_s=opened,now_s=opened+.03,deadline_s=opened+.05,limits=LIMITS,
                                              steering_profile=PROFILE if steer else None)
                    encoded = BytesIO()
                    write_reply(encoded,reply)
                    encoded.seek(0)
                    applied = resolve_reply(raw.stamp,raw.sha256,read_reply(encoded,allow_steering=steer),
                                            received_s=opened+.04,deadline_s=opened+.05,allow_steering=steer)
                    assert applied.status == 'candidate', applied.status
                    control = applied.control
                    assert control[0] < -.25 if steer else control[0] == 0.
                report.append({'tick':tick,'frame':frame,'model_pose': (ref.x,ref.y,ref.heading),
                               'previous_control':before,'next_control':control if tick<TICKS else None})
        if tick != TICKS:
            state = advance_ue(state, control)
    return report


def main():
    turning = run_episode(True)
    straight = run_episode(False)
    goal = planted_pose((TICKS-1)*DT,K_LEFT)
    assert turning[0]['model_pose'] == straight[0]['model_pose']
    assert turning[1]['model_pose'][1] > .02 and straight[1]['model_pose'][1] == 0.
    assert turning[-1]['model_pose'][2] > .3 and straight[-1]['model_pose'][2] == 0.
    errors = [hypot(path[-1]['model_pose'][0]-goal[0],path[-1]['model_pose'][1]-goal[1]) for path in (turning,straight)]
    assert errors[0] < .01 and errors[1] > 1., errors
    print(json.dumps({'kind':'synthetic_ideal_bicycle_loop', 'carla_started':False, 'camera_images':'synthetic',
                      'dynamics_hz':20,'controller_hz':4,'base_pose_recomputed_from_sensors':True,
                      'planted_world_goal':goal,'turning_end_xy_error_m':errors[0],'straight_end_xy_error_m':errors[1],
                      'turning':turning,'straight':straight},indent=2))


if __name__ == '__main__':
    main()
