import ast
from array import array
from io import BytesIO
from math import atan, cos, degrees, exp, log, pi, radians, sin, tan
from pathlib import Path
import unittest

from carla_navfix import GPS, IMU, SPEED, PlanarNavFixProducer
from carla_wire import CAMERA_BYTES, CAMERA_NAMES, CAMERA_SHAPE, FrameStamp, pack_sensors, read_observation, write_observation


ORIGIN = (42., 28., 12.)
FRAME = 1001
TIME = .2
AXLE = (-1.35, 0., -.2)


def geo(x=0., y=0., z=0., origin=ORIGIN):
    lat, lon, alt = origin
    phi = radians(lat)
    scale = 6378137. * cos(phi)
    latitude = degrees(2. * atan(exp(log(tan(pi/4. + phi/2.)) - y/scale)) - pi/2.)
    longitude = (lon + degrees(x/scale) + 180.) % 360. - 180.
    return latitude, longitude, alt + z


def packet(index=0, *, heading=0., speed=5., position=ORIGIN, accel=(0., 0., 9.81)):
    frame = FRAME + index
    return {GPS: (frame, array('d', position)),
            IMU: (frame, array('d', (*accel, 0., 0., 0., heading))),
            SPEED: (frame, {'speed': speed})}


class PlanarNavTests(unittest.TestCase):
    def producer(self):
        return PlanarNavFixProducer(session='dev10.fixture', rear_axle_in_actor_ue_m=AXLE, planar_verified=True)

    def step(self, estimator, index, **values):
        return estimator.update(packet(index, **values), frame=FRAME + index, game_time_s=TIME + index * .05)

    def test_requires_explicit_planar_calibration_and_declares_rear_axle_mount(self):
        for mount, verified in ((AXLE, False), ((-1.3, .05, -.2), True), ((-3.1, 0., 0.), True)):
            with self.assertRaises(ValueError):
                PlanarNavFixProducer(session='route', rear_axle_in_actor_ue_m=mount, planar_verified=verified)
        gps, imu, speed = self.producer().sensor_specs()
        self.assertEqual((gps['x'], gps['y'], gps['z']), AXLE)
        self.assertEqual((gps['type'], imu['type'], speed['type']),
                         ('sensor.other.gnss', 'sensor.other.imu', 'sensor.speedometer'))
        self.assertEqual((imu['roll'], imu['pitch'], imu['yaw']), (0., 0., 0.))

    def test_carla_compass_cardinal_axes_and_position(self):
        for compass, yaw, east, south in ((0., -90., 0., -.25), (pi/2., 0., .25, 0.),
                                           (pi, 90., 0., .25), (3.*pi/2., -180., -.25, 0.)):
            with self.subTest(compass=compass):
                estimator = self.producer()
                self.assertIsNone(self.step(estimator, 0, heading=compass).fix)
                ready = self.step(estimator, 1, heading=compass, position=geo(east, south))
                self.assertEqual(ready.stamp, FrameStamp('dev10.fixture', FRAME+1, 250000))
                self.assertEqual(ready.reason, 'ready')
                self.assertEqual(ready.fix.pose_xyz_rpy_ue[3:], (0., 0., yaw))
                self.assertAlmostEqual(ready.fix.pose_xyz_rpy_ue[0], east, places=7)
                self.assertAlmostEqual(ready.fix.pose_xyz_rpy_ue[1], south, places=7)
                self.assertEqual(ready.fix.motion_ue, (5., 0., 0., 0.))

    def test_local_dateline_crossing_is_not_a_teleport(self):
        origin = (0., 179.999999, 0.)
        ending = geo(.25, origin=origin)
        self.assertLess(ending[1], -179.)
        estimator = self.producer()
        self.step(estimator, 0, position=origin, heading=pi/2.)
        ready = self.step(estimator, 1, position=ending, heading=pi/2.)
        self.assertAlmostEqual(ready.fix.pose_xyz_rpy_ue[0], .25, places=7)

    def test_wrap_turn_and_noisy_gps_do_not_invent_acceleration(self):
        estimator = self.producer()
        a, b = 3.*pi/2. - .01, 3.*pi/2. + .01
        self.step(estimator, 0, heading=a, speed=4.)
        # Noise in geodetic position does not differentiate into the motion estimate.
        fix = self.step(estimator, 1, heading=b, speed=4.05, position=geo(.35, -.6, .05),
                        accel=(4., -8., 10.)).fix
        self.assertAlmostEqual(fix.motion_ue[2], 1.)
        self.assertAlmostEqual(fix.motion_ue[3], 1.62)
        self.assertAlmostEqual(fix.pose_xyz_rpy_ue[5], -180. + degrees(.01))
        self.assertLess(fix.pose_xyz_rpy_ue[0], 0.)
        self.assertEqual(fix.pose_xyz_rpy_ue[3:5], (0., 0.))

    def test_compass_roundoff_at_north_and_off_lattice_clock(self):
        estimator = self.producer()
        self.step(estimator, 0, heading=2.*pi + 1e-7)
        with self.assertRaisesRegex(ValueError, '20 Hz'):
            estimator.update(packet(1), frame=FRAME+1, game_time_s=.250003)
        fix = estimator.update(packet(1, position=geo(y=-.25)), frame=FRAME+1, game_time_s=.2500004).fix
        self.assertEqual(fix.stamp.sim_us, 250000)
        self.assertAlmostEqual(fix.motion_ue[3], -1e-5, places=6)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.step(estimator, 1)

    def test_no_fix_for_stale_missing_malformed_or_privileged_input(self):
        estimator = self.producer()
        with self.assertRaisesRegex(ValueError, 'permitted navigation'):
            estimator.update(dict(packet(), hero=object()), frame=FRAME, game_time_s=TIME)
        self.step(estimator, 0)
        stale = packet(1)
        stale[SPEED] = packet()[SPEED]
        result = estimator.update(stale, frame=FRAME+1, game_time_s=.25)
        self.assertEqual(result.reason, 'sensor_frame_mismatch')
        self.assertIsNone(result.fix)
        missing = packet(2)
        del missing[GPS]
        result = estimator.update(missing, frame=FRAME+2, game_time_s=.3)
        self.assertEqual(result.reason, 'missing_sensor')
        self.assertIsNone(result.fix)
        for index, value in ((3, float('nan')), (4, -1.)):
            res = self.step(estimator, index, speed=value)
            self.assertEqual(res.reason, 'invalid_sensor')
            self.assertIsNone(res.fix)
        self.assertEqual(self.step(estimator, 5, position=geo(y=-1.25)).reason, 'warming_up_after_gap')
        fix = self.step(estimator, 6, position=geo(y=-1.5)).fix
        self.assertAlmostEqual(fix.pose_xyz_rpy_ue[1], -1.5, places=7)

    def test_small_negative_stationary_readings_cannot_permanently_lose_navigation(self):
        estimator = self.producer()
        for i in range(10):
            value = -.0056 if i % 2 else 0.
            result = self.step(estimator, i, speed=value, heading=pi/2.)
            self.assertEqual(result.reason, 'warming_up' if i == 0 else 'ready')
            if i:
                self.assertEqual(result.fix.motion_ue[:3], (0., 0., 0.))
        self.assertEqual(self.step(estimator, 10, speed=-.011).reason, 'invalid_sensor')

    def test_opt_in_motion_filter_rejects_a_transient_but_keeps_acceleration(self):
        estimator = PlanarNavFixProducer(session='filtered', rear_axle_in_actor_ue_m=AXLE,
                                        planar_verified=True, filter_ax=True)
        for i,speed in enumerate((0.,0.,0.,0.,0.,.4,.4,.45,.50,.55,.60)):
            result = self.step(estimator,i,speed=speed,heading=pi/2.)
            if i == 5:
                self.assertEqual(result.fix.motion_ue[0],.4)
                self.assertAlmostEqual(result.fix.motion_ue[2],0.)
            if i == 10:
                self.assertAlmostEqual(result.fix.motion_ue[2],1.)
        self.assertEqual(self.step(estimator,11,speed=10.).reason,'outside_planar_motion_profile')

    def test_impact_never_publishes_reverse_motion_or_reuses_the_impulse(self):
        nav = PlanarNavFixProducer(session='impact', rear_axle_in_actor_ue_m=AXLE,
                                   planar_verified=True, filter_ax=True, protect_rollback=True)
        self.step(nav, 0, speed=3.58)
        for i, speed in enumerate((-.474, -.4, -.1, -.02, 0., -.023, 0.), 1):
            sample = self.step(nav, i, speed=speed)
            self.assertEqual(sample.reason, 'rollback_protective' if speed < 0. else 'motion_protective')
            self.assertIsNone(sample.fix)
        self.assertEqual(self.step(nav, 8, speed=0.).fix.motion_ue[:3], (0., 0., 0.))
        self.assertEqual(self.step(nav, 9, speed=10.).reason, 'motion_protective')

    def test_abrupt_deceleration_without_reversal_holds_brake_for_recovery(self):
        nav = PlanarNavFixProducer(session='decel', rear_axle_in_actor_ue_m=AXLE,
                                   planar_verified=True, filter_ax=True, protect_rollback=True)
        self.step(nav, 0, speed=1.6014)
        for i, velocity in enumerate((.3417, .31), 1):
            sample = self.step(nav, i, speed=velocity)
            self.assertEqual((sample.reason, sample.fix), ('motion_protective', None))
        self.assertAlmostEqual(self.step(nav, 3, speed=.31).fix.motion_ue[2], 0.)

    def test_reverse_at_start_does_not_hide_corrupt_measurements(self):
        nav = PlanarNavFixProducer(session='reverse', rear_axle_in_actor_ue_m=AXLE,
                                   planar_verified=True, protect_rollback=True)
        self.assertEqual(self.step(nav, 0, speed=-.15).reason, 'rollback_protective')
        self.assertEqual(self.step(nav, 1, speed=-66.).reason, 'invalid_sensor')
        self.assertEqual(self.step(nav, 2, speed=-.1, position=geo(20.)).reason, 'gnss_outlier')
        self.assertEqual(self.step(nav, 3, speed=0.).reason, 'motion_protective')
        self.assertEqual(self.step(nav, 4, speed=0.).reason, 'motion_protective')
        self.assertEqual(self.step(nav, 5, speed=0.).reason, 'ready')

    def test_stopped_sensor_does_not_replay_stale_braking_acceleration(self):
        estimator = PlanarNavFixProducer(session='stopped', rear_axle_in_actor_ue_m=AXLE,
                                        planar_verified=True, filter_ax=True)
        for i,speed in enumerate((1.,.8,.6,.4,.2,.0048,0.,0.)):
            fix = self.step(estimator,i,speed=speed,heading=pi/2.).fix
            if i>=6:
                self.assertEqual(fix.motion_ue[2],0.)

    def test_outlier_does_not_replace_pose_and_long_gap_is_not_rebased(self):
        estimator = self.producer()
        self.step(estimator, 0, heading=pi/2.)
        self.assertEqual(self.step(estimator, 1, heading=pi/2., position=geo(6.)).reason, 'gnss_outlier')
        reacq = self.step(estimator, 2, heading=pi/2., position=geo(.5))
        self.assertEqual(reacq.reason, 'warming_up_after_gap')
        self.assertIsNone(reacq.fix)
        self.assertAlmostEqual(self.step(estimator, 3, heading=pi/2., position=geo(.75)).fix.pose_xyz_rpy_ue[0], .75, places=7)
        for index in (9, 10):
            result = self.step(estimator, index, heading=pi/2., position=geo(index*.25))
            self.assertEqual(result.reason, 'navigation_lost')
            self.assertIsNone(result.fix)

    def test_abrupt_motion_and_malformed_binary_vector_are_withheld(self):
        estimator = self.producer()
        self.step(estimator, 0)
        self.assertEqual(self.step(estimator, 1, heading=pi/2.).reason, 'outside_planar_motion_profile')
        invalid = packet(2)
        invalid[IMU] = (FRAME+2, array('f', [0.] * 7))
        self.assertEqual(estimator.update(invalid, frame=FRAME+2, game_time_s=.3).reason, 'invalid_sensor')

    def test_ready_fix_roundtrips_with_pinned_six_camera_wire(self):
        estimator = self.producer()
        self.step(estimator, 0, heading=pi/2.)
        fix = self.step(estimator, 1, heading=pi/2., position=geo(.25)).fix
        view = memoryview(b'\x11\x55\x77\xff' * (CAMERA_BYTES//4)).cast('B', shape=CAMERA_SHAPE)
        data = {tag: (FRAME + 1, view) for tag in CAMERA_NAMES}
        observation = pack_sensors(data, session=fix.stamp.session, frame=FRAME+1, game_time_s=.25, navigation=fix)
        binary = BytesIO()
        write_observation(binary, observation)
        binary.seek(0)
        decoded = read_observation(binary)
        self.assertEqual(decoded.navigation, fix)
        self.assertEqual(decoded.sha256, observation.sha256)
        self.assertTrue(all(b[:4]==b'\x11\x55\x77\xff' for b in decoded.bgra))
        self.assertIsNone(read_observation(binary))
        with self.assertRaisesRegex(ValueError, 'same GameTime frame'):
            pack_sensors(data, session=fix.stamp.session, frame=FRAME+1, game_time_s=.3, navigation=fix)

    def test_python37_grammar_syntax(self):
        source = (Path(__file__).parent / 'carla_navfix.py').read_text(encoding='utf-8')
        ast.parse(source, feature_version=(3, 7))


if __name__ == '__main__':
    unittest.main()
