from dataclasses import replace
from io import BytesIO
from math import atan, cos, sin
import unittest

import numpy as np

from carla_adapter import BoundDecision, SensorHistory, translate_control
from carla_steering import SimulatorLongitudinalProfile, SimulatorSteeringProfile
from carla_wire import CAMERA_BYTES, FrameStamp, NavFix, RawObservation, read_reply, resolve_reply, write_reply
from hybrid_drive.contracts.planning import Candidate, CandidateSet
from hybrid_drive.contracts.slow import RiskStatus, SlowRequest, SlowResult
from hybrid_drive.contracts.trajectory import Pose2D, Trajectory
from hybrid_drive.safety.arbiter import SafetyArbiter
from hybrid_drive.safety.fallback import BrakingConfig
from hybrid_drive.safety.kinematics import KinematicLimits


DEFAULT = SimulatorSteeringProfile(2.8, .55, 1., 9.)
LIMITS = KinematicLimits(.5, 20., 8., 50.)


def arc(speed, curvature, *, acceleration=0.):
    t = np.arange(1., 6.) * .5
    distances = speed*t + acceleration*t*t/2.
    if curvature == 0.:
        poses = [(d, 0., 0.) for d in distances]
    else:
        poses = [(sin(d*curvature)/curvature, (1.-cos(d*curvature))/curvature, d*curvature) for d in distances]
    return Trajectory(poses, .5)


class SimulatorSteeringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stamp = FrameStamp('steering.fixture', 1002, 250_000)
        history = SensorHistory(session=stamp.session, rear_axle_in_actor_ue_m=(-1.3, 0., 0.), pinhole_verified=True)
        fake_rgb = bytes(CAMERA_BYTES)
        nav = NavFix(stamp, (2., 4., 1., 0., 0., 0.), (4., 0., 0., 0.))
        cls.current = history.accept(RawObservation(nav, (fake_rgb,) * 6)).current
        cls.arbiter = SafetyArbiter(LIMITS, BrakingConfig(4., 4.))

    def plan(self, *candidates, ref=Pose2D(2., -4., 0.)):
        return CandidateSet('plan', self.current.low.snapshot_id, .25, ref, tuple(candidates))

    def bound(self, plan, **kwargs):
        return BoundDecision.for_frame(self.current, self.arbiter.decide(
            plan, self.current.low.motion, now_monotonic_s=10.02, now_sim_s=.25, **kwargs))

    def call(self, plan, bound, **kwargs):
        args = dict(opened_s=10., now_s=10.03, deadline_s=10.05, limits=LIMITS, steering_profile=DEFAULT)
        args.update(kwargs)
        return translate_control(self.current, plan, bound, **args)

    def candidate(self, curvature, *, a=0.):
        return Candidate('choice', arc(4., curvature, acceleration=a))

    def test_explicit_config_finite_sorted_and_in_profile(self):
        for changes in (dict(wheelbase_m=0.), dict(max_wheel_angle_rad=float('nan')), dict(max_wheel_angle_rad=90.),
                        dict(min_speed_mps=9.), dict(max_lookahead_m=1.5), dict(min_speed_mps=True)):
            with self.assertRaises(ValueError):
                replace(DEFAULT, **changes)

    def test_curve_sign_and_arc_length_longitudinal_control(self):
        for curvature, acceleration in ((.06, .8), (-.06, -.9), (.06, 0.)):
            with self.subTest(curvature=curvature, acceleration=acceleration):
                plan = self.plan(self.candidate(curvature, a=acceleration))
                bound = self.bound(plan)
                reply = self.call(plan, bound)
                self.assertEqual(reply.status, 'candidate')
                np.testing.assert_allclose(reply.control, (-atan(2.8*curvature)/.55, max(0., acceleration/2.),
                                                          max(0., -acceleration/6.)), atol=1e-12)
                default = self.call(plan, bound, steering_profile=None)
                self.assertEqual((default.status, default.control), ('controller_scope', (0., 0., 1.)))

    def test_measured_actuation_is_used_for_the_same_bound_candidate(self):
        plan = self.plan(self.candidate(.06, a=.5))
        profile = SimulatorLongitudinalProfile((0.,1.5,8.), (0.,.1125,.6), .5, .65, .18, .45, .05)
        steering = replace(DEFAULT, max_command=.35)
        result = self.call(plan, self.bound(plan), steering_profile=steering, longitudinal_profile=profile)
        # Requested ramp ends at 1.5 m/s², yielding a 4.75 m/s tracking target.
        self.assertEqual(result.status, 'candidate')
        np.testing.assert_allclose(result.control, (-.35*atan(2.8*.06)/.55, .615, 0.))

    def test_bounded_velocity_feedback_does_not_extrapolate_or_launch_a_stop(self):
        profile = SimulatorLongitudinalProfile((0.,5.), (0.,.45), .5, .65, .18, .45, .05)
        self.assertEqual(profile.command(0., 0.), (0., 1.))
        self.assertEqual(profile.command(0., .001), (0., 1.))
        self.assertEqual(profile.command(0., .2), (.5, 0.))
        self.assertEqual(profile.command(0., 5.), (.65, 0.))
        self.assertEqual(profile.command(3., 1.), (0., .18))
        self.assertAlmostEqual(profile.command(3., 2.8)[1], .45*.15)
        self.assertIsNone(profile.command(5.01, 4.))
        self.assertIsNone(profile.command(4., 5.01))
        self.assertIsNone(profile.command(4., float('nan')))
        for changes in (dict(speed_mps=(1.,5.)), dict(coast_throttle=(0.,.8)), dict(max_brake=.0),
                        dict(launch_throttle=.7), dict(speed_gain=float('inf'))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(profile,**changes)

    def test_launch_floor_does_not_disappear_before_the_first_rolling_knot(self):
        profile = SimulatorLongitudinalProfile((0.,1.5,5.), (0.,.35,.45), .5, .65, .18, .45, .05)
        for speed, expected in ((.1,.49),(.7,.43),(1.4,.36)):
            thrust, brake = profile.command(speed,speed+.1)
            self.assertGreaterEqual(thrust + 1e-12, expected)
            self.assertEqual(brake,0.)
        self.assertLess(profile.command(.2,.2)[0],.1)
        self.assertEqual(profile.command(.2,.05)[0],0.)

    def test_jerk_limited_launch_uses_the_second_interval_to_confirm_recovery(self):
        from carla_adapter import _longitudinal_effort
        from hybrid_drive.contracts.motion import EgoMotion
        from hybrid_drive.fast.forecast_proposals import _planning_profile_x

        profile = SimulatorLongitudinalProfile((0.,1.5,5.), (0.,.35,.45), .5, .65, .18, .45, .05)
        motion = EgoMotion(.66,0.,-.55,0.)
        d1,d2 = _planning_profile_x((.5,1.), motion.vx_mps, 1., motion.ax_mps2)
        assert d1 < .5*motion.vx_mps  # Initial drag is overcome before the horizon ends.
        holding = _longitudinal_effort(d1, motion, .5, profile)
        recovering = _longitudinal_effort(d1, motion, .5, profile, next_distance=d2-d1)
        self.assertLess(holding[0],.2)
        self.assertGreater(recovering[0],.4)
        self.assertEqual(recovering[1],0.)

    def test_positive_measured_acceleration_does_not_command_thrust_for_a_slowing_path(self):
        from carla_adapter import _longitudinal_effort
        from hybrid_drive.contracts.motion import EgoMotion
        from hybrid_drive.fast.forecast_proposals import _planning_profile_x

        profile = SimulatorLongitudinalProfile((0.,1.5,5.), (0.,.35,.45), .5, .65, .18, .45, .05)
        motion = EgoMotion(3.8,0.,2.8,0.)
        d1,d2 = _planning_profile_x((.5,1.), motion.vx_mps, -1.2, motion.ax_mps2)
        assert d1 > .5*motion.vx_mps
        effort = _longitudinal_effort(d1, motion, .5, profile, next_distance=d2-d1)
        self.assertEqual(effort[0],0.)
        self.assertGreater(effort[1],0.)

    def test_only_selected_candidate_may_command_steering(self):
        plan = self.plan(Candidate('first-left', arc(4., .06)), Candidate('second-right', arc(4., -.06)))
        fast = self.bound(plan)
        self.assertLess(self.call(plan, fast).control[0], 0.)
        request = SlowRequest('negate-first', plan, 10.01, 10.03, .30, 'fixture')
        decision = SlowResult(request.request_id, plan.snapshot_id, plan.plan_id, plan.candidates_hash,
                              'fixture', RiskStatus.VETO, ('first-left',))
        bound = self.bound(plan, request=request, result=decision, received_at_monotonic_s=10.015)
        self.assertEqual(bound.decision.selection.candidate_id, 'second-right')
        self.assertAlmostEqual(self.call(plan, bound).control[0], atan(2.8*.06)/.55)

    def test_no_saturation_when_geometry_speed_or_effort_exceeds_profile(self):
        cases = ((.06, 0., replace(DEFAULT, max_wheel_angle_rad=.08)),
                 (.06, 0., replace(DEFAULT, max_speed_mps=3.9)),
                 (.06, 0., replace(DEFAULT, min_lookahead_m=10., max_lookahead_m=11.)),
                 (.06, 2.2, replace(DEFAULT, max_speed_mps=10.)))
        for curvature, a, profile in cases:
            plan = self.plan(self.candidate(curvature, a=a))
            bound = self.bound(plan)
            self.assertEqual(bound.decision.selection.candidate_id, 'choice')  # Kinematics alone did allow it.
            fail = self.call(plan, bound, steering_profile=profile)
            self.assertEqual((fail.status, fail.control), ('controller_scope', (0., 0., 1.)))

    def test_lateral_pose_inconsistent_with_heading_and_stationary_rotation_are_not_curves(self):
        t = np.arange(1., 6.) * .5
        geometries = (np.column_stack((4*t, t, t*0.)), np.column_stack(([2.,3.,3.2,3.2,3.2], t*0., [0.,0.,0.,.1,.1])))
        for poses in geometries:
            plan = self.plan(Candidate('unsupported', Trajectory(poses, .5)))
            bound = self.bound(plan)
            self.assertEqual(bound.decision.selection.candidate_id, 'unsupported')
            self.assertEqual(self.call(plan, bound).status, 'controller_scope')

    def test_same_stale_identity_clock_plan_and_admissibility_guards(self):
        plan = self.plan(self.candidate(.06))
        bound = self.bound(plan)
        select = bound.decision.selection
        bad = replace(select, assessments=(replace(select.assessments[0], vetoed=True),))
        swapped = replace(select, trajectory=arc(4., -.06))
        for candidate, result, options, status in (
            (plan, replace(bound, source_sha256='0'*64), {}, 'stale_frame'),
            (plan, replace(bound, low_snapshot_sha256='0'*64), {}, 'stale_frame'),
            (replace(plan, reference_pose=Pose2D(0., 0., 0.)), bound, {}, 'stale_plan'),
            (plan, bound, {'now_s': 10.051}, 'deadline_expired'),
            (plan, bound, {'now_s': 10.011}, 'invalid_timing'),
            (plan, replace(bound, decision=replace(bound.decision, selection=bad)), {}, 'inadmissible'),
            (plan, replace(bound, decision=replace(bound.decision, selection=swapped)), {}, 'inadmissible'),
            (plan, bound, {'limits': KinematicLimits(.5, 20., .1, 50.)}, 'inadmissible'),
            (plan, None, {}, 'no_decision'),
        ):
            reply = self.call(candidate, result, **options)
            self.assertEqual((reply.status, reply.control), (status, (0., 0., 1.)))

    def test_sender_decoder_and_receiver_each_require_opt_in(self):
        plan = self.plan(self.candidate(.06))
        reply = self.call(plan, self.bound(plan))
        wire = BytesIO()
        write_reply(wire, reply)
        with self.assertRaisesRegex(ValueError, 'scope'):
            read_reply(BytesIO(wire.getvalue()))
        decoded = read_reply(BytesIO(wire.getvalue()), allow_steering=True)
        self.assertEqual(reply, decoded)
        stamp, digest = self.current.stamp, self.current.source_sha256
        self.assertEqual(resolve_reply(stamp, digest, decoded, received_s=10.04, deadline_s=10.05).status,
                         'controller_scope')
        self.assertEqual(resolve_reply(stamp, digest, decoded, received_s=10.04, deadline_s=10.05, allow_steering=True), decoded)
        self.assertEqual(resolve_reply(stamp, digest, decoded, received_s=10.06, deadline_s=10.05, allow_steering=True).status,
                         'deadline_expired')
        self.assertEqual(resolve_reply(stamp, '0'*64, decoded, received_s=10.04, deadline_s=10.05, allow_steering=True).status,
                         'stale_frame')

    def test_straight_default_and_opt_in_have_same_wire_bytes(self):
        plan = self.plan(self.candidate(0., a=.5))
        b = self.bound(plan)
        expected, optional = self.call(plan, b, steering_profile=None), self.call(plan, b)
        self.assertEqual(expected.control, (0., .25, 0.))
        wire1, wire2 = BytesIO(), BytesIO()
        write_reply(wire1, expected)
        write_reply(wire2, optional)
        self.assertEqual(wire1.getvalue(), wire2.getvalue())


if __name__ == '__main__':
    unittest.main()
