from dataclasses import replace
from io import BytesIO
import ast
import json
from math import atan2
from pathlib import Path
from struct import pack, unpack
import unittest

import numpy as np

from carla_adapter import BoundDecision, LOW_SIZE, SensorHistory, translate_control, _build_rig
from carla_wire import (
    BODY_BYTES, CAMERA_NAMES, CAMERA_SHAPE, HEIGHT, WIDTH, ControlReply, FrameStamp, NavFix,
    RawObservation, camera_sensor_specs, pack_sensors, read_observation, read_reply, resolve_reply,
    write_observation, write_reply,
)
from hybrid_drive.contracts.planning import Candidate, CandidateSet
from hybrid_drive.contracts.sensors import SURROUND_ORDER, TimingBasis
from hybrid_drive.contracts.trajectory import Pose2D, Trajectory
from hybrid_drive.geometry.camera import project_segments
from hybrid_drive.geometry.rigid import invert_pose
from hybrid_drive.safety.arbiter import SafetyArbiter
from hybrid_drive.safety.fallback import BrakingConfig
from hybrid_drive.safety.kinematics import KinematicLimits


class AdapterFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images = {}
        for i, name in enumerate(CAMERA_NAMES):
            array = np.empty(CAMERA_SHAPE, dtype=np.uint8)
            array[...] = i + 17, i + 64, i + 150, 199
            array.flags.writeable = False
            cls.images[name] = array
        cls.immutable_buffers = tuple(cls.images[name].tobytes() for name in CAMERA_NAMES)

    def packet(self, frame=35, sim_us=100_000, session="route3255", *, pose=(10., 20., 1., 0., 0., 90.)):
        stamp = FrameStamp(session, frame, sim_us)
        return RawObservation(NavFix(stamp, pose, (6., 0., 0., 0.)), self.immutable_buffers)

    @staticmethod
    def history():
        return SensorHistory(session="route3255", rear_axle_in_actor_ue_m=(-1.4, 0., 0.), pinhole_verified=True)

    def test_rear_overlap_keeps_front_calibration_and_changes_rear_visibility(self):
        axle=(-1.35,0.,-.2)
        old_id,old=_build_rig(axle,'near_stereo')
        new_id,new=_build_rig(axle,'rear_overlap_lab')
        assert old_id!=new_id
        for a,b in zip(old[:3],new[:3],strict=True):
            np.testing.assert_array_equal(a.intrinsic,b.intrinsic)
            np.testing.assert_array_equal(a.ego_to_camera,b.ego_to_camera)
        # A patch behind the rear axle was not a three-camera observation.
        xyz=np.array((-5.0,.62,.44,1.))
        def names(cals):
            found=set()
            for c in cals:
                projected=c.intrinsic@(c.ego_to_camera@xyz)[:3]
                if projected[2]<=c.near_m:
                    continue
                x,y=projected[:2]/projected[2]
                if 1.<x<c.width-2. and 1.<y<c.height-2.:
                    found.add(c.name)
            return found
        assert not {'CAM_L2','CAM_R2'}<=names(old)
        assert {'CAM_B0','CAM_L2','CAM_R2'}<=names(new)

    def test_actual_wrapper_tuple_shape_rgb_and_axis_mirroring(self):
        stamp = FrameStamp("route3255", 35, 100_000)
        nav = NavFix(stamp, (10., 20., 1., 0., 0., 90.), (6., .15, .2, .3))
        camera_data = {name: (np.int64(35), self.images[name]) for name in reversed(CAMERA_NAMES)}
        packed = pack_sensors(camera_data, session=stamp.session, frame=stamp.frame, game_time_s=.1000000004, navigation=nav)
        obs = self.history().accept(packed).current
        for snapshot in (obs.high, obs.low):
            self.assertEqual(snapshot.snapshot_id, "carla.route3255.35")
            self.assertEqual(snapshot.ref_time_us, 100_000)
            self.assertIs(snapshot.timing, TimingBasis.SOURCE_ASSOCIATION)
            self.assertIsNone(snapshot.measured_skew_us)
            self.assertIsNone(snapshot.max_skew_us)
            self.assertTrue(all(v.capture_us is None for v in snapshot.views))
            self.assertEqual(tuple(v.direction for v in snapshot.views), SURROUND_ORDER)
            self.assertEqual(tuple(v.calibration.name for v in snapshot.views), CAMERA_NAMES)
            self.assertEqual(snapshot.motion.vy_mps, -.15)
            self.assertEqual(snapshot.motion.ay_mps2, -.3)
            np.testing.assert_allclose(snapshot.ego_to_world[:3, 3], (10., -20., 1.))
            np.testing.assert_allclose(snapshot.ego_to_world[:3, 0], (0., -1., 0.), atol=1e-10)
            for i, view in enumerate(snapshot.views):
                np.testing.assert_array_equal(view.rgb[0, 0, :], (i + 150, i + 64, i + 17))
        self.assertEqual(obs.high.views[0].rgb.shape, (HEIGHT, WIDTH, 3))
        self.assertEqual(obs.low.views[0].rgb.shape, (LOW_SIZE[1], LOW_SIZE[0], 3))

    def test_optical_projection_rear_axle_and_pixel_center_scaling(self):
        obs = self.history().accept(self.packet()).current
        front = obs.high.views[0].calibration
        point_line = [[12.6, 1., 1.65], [12.6, 0., 1.65]]
        uc_hi, = project_segments(point_line, front)
        uc_lo, = project_segments(point_line, obs.low.views[0].calibration)
        np.testing.assert_allclose(uc_hi, ((720., 450.), (800., 450.)))
        np.testing.assert_allclose(uc_lo, (np.array(uc_hi) + .5) * np.divide(LOW_SIZE, (WIDTH, HEIGHT)) - .5)
        actual_yaw = []
        for spec, view in zip(camera_sensor_specs(), obs.high.views, strict=True):
            self.assertEqual(spec["type"], "sensor.camera.rgb")
            optical_axis_in_ego = invert_pose(view.calibration.ego_to_camera)[:3, 2]
            actual_yaw.append(atan2(optical_axis_in_ego[1], optical_axis_in_ego[0]) * 180 / np.pi)
        np.testing.assert_allclose(actual_yaw, (0., 55., -55., 115., -115., -180.))

    def test_reject_incompatible_profiles_and_payload_before_copy(self):
        with self.assertRaisesRegex(ValueError, "pinhole"):
            SensorHistory(session="route3255", rear_axle_in_actor_ue_m=(-1.4, 0., 0.), pinhole_verified=False)
        nav = self.packet().navigation
        sources = {name: (35, image) for name, image in self.images.items()}
        extra = sources | {"actors": object()}
        stale = sources | {"CAM_F0": (34, self.images["CAM_F0"])}
        wrong_channels = sources | {"CAM_F0": (35, self.images["CAM_F0"][..., :3])}
        reversed_stride = sources | {"CAM_L0": (35, self.images["CAM_L0"][:, ::-1, :])}
        for data in (extra, stale, wrong_channels, reversed_stride):
            with self.assertRaises(ValueError):
                pack_sensors(data, session="route3255", frame=35, game_time_s=.10, navigation=nav)
        with self.assertRaisesRegex(ValueError, "Navigation"):
            pack_sensors(sources, session="route3255", frame=35, game_time_s=.15, navigation=nav)

    def test_history_uses_same_session_exact_tenth_tick_no_mutation_on_error(self):
        history = self.history()
        start = history.accept(self.packet())
        self.assertIsNone(start.previous)
        self.assertIsNone(history.accept(self.packet(frame=44, sim_us=550_000)).previous)
        with self.assertRaisesRegex(ValueError, "fixed 20 Hz"):
            history.accept(self.packet(frame=45, sim_us=700_000))
        with self.assertRaisesRegex(ValueError, "different CARLA sessions"):
            history.accept(self.packet(frame=45, sim_us=600_000, session="new_route"))
        pair = history.accept(self.packet(frame=45, sim_us=600_000))
        self.assertIs(pair.previous, start.current)
        self.assertEqual(pair.current.high.ref_time_us - pair.previous.high.ref_time_us, 500_000)
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            history.accept(self.packet(frame=45, sim_us=600_000))
        self.assertIsNone(history.accept(self.packet(frame=46, sim_us=650_000)).previous)

    def test_wire_roundtrip_rejects_truncated_and_mutated_camera_bodies(self):
        initial = self.packet()
        wire = BytesIO()
        write_observation(wire, initial)
        transaction_bytes = wire.tell()
        self.assertGreater(transaction_bytes, BODY_BYTES)
        self.assertLess(transaction_bytes, BODY_BYTES + 2048)
        wire.seek(0)
        decoded = read_observation(wire)
        self.assertEqual(decoded.navigation, initial.navigation)
        self.assertEqual(decoded.bgra, initial.bgra)
        self.assertEqual(decoded.sha256, initial.sha256)
        self.assertIsNone(read_observation(wire))
        del decoded
        wire.seek(transaction_bytes-1)
        wire.write(b"\x00")
        wire.seek(0)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            read_observation(wire)
        wire.truncate(transaction_bytes-2)
        wire.seek(0)
        with self.assertRaisesRegex(ValueError, "Truncated"):
            read_observation(wire)

    def test_wire_rejects_oversized_header_duplicate_or_bad_shape_before_reading_body(self):
        wire = BytesIO()
        write_observation(wire, self.packet())
        wire.seek(0)
        _, size = unpack("!4sI", wire.read(8))
        header = json.loads(wire.read(size))
        header["shape"] = [6, 900, 1600, 3]
        malformed = json.dumps(header).encode()
        duplicate = b'{"session":"first","session":"second"}'
        for body in (pack("!4sI", b"MVF1", 2**31), pack("!4sI", b"MVF1", len(duplicate)) + duplicate,
                     pack("!4sI", b"MVF1", len(malformed)) + malformed):
            with self.assertRaises(ValueError):
                read_observation(BytesIO(body))
        ast.parse(Path(__file__).with_name("carla_wire.py").read_text(), feature_version=(3, 7))


class ControlTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        blob = np.zeros(CAMERA_SHAPE, dtype=np.uint8).tobytes()
        stamp = FrameStamp("route3255", 45, 600_000)
        obs = RawObservation(NavFix(stamp, (5., 4., 0., 0., 0., 0.), (6., 0., 0., 0.)), (blob,) * 6)
        history = SensorHistory(session=stamp.session, rear_axle_in_actor_ue_m=(-1.4, 0., 0.), pinhole_verified=True)
        cls.current = history.accept(obs).current
        cls.limits = KinematicLimits(.5, 20., 8., 20.)
        cls.arbiter = SafetyArbiter(cls.limits, BrakingConfig(4., 4.))

    def plan(self, a, *, ydot=0., plan_id="current"):
        t = np.arange(1, 6) * .5
        path = np.column_stack((6. * t + .5 * a * t*t, ydot*t, t*0.))
        ref = Pose2D(5., -4., 0.)
        return CandidateSet(plan_id, self.current.low.snapshot_id, .60, ref,
                            (Candidate("alternative", Trajectory(path, .5)),))

    def bound(self, plan):
        result = self.arbiter.decide(plan, self.current.low.motion, now_monotonic_s=10.02, now_sim_s=.60)
        return BoundDecision.for_frame(self.current, result)

    def command(self, plan, bound, **kwargs):
        options = dict(opened_s=10., now_s=10.03, deadline_s=10.05, limits=self.limits)
        options.update(kwargs)
        return translate_control(self.current, plan, bound, **options)

    def test_fresh_admissible_candidate_converts_to_sim_only_throttle_or_brake(self):
        for a, wanted in ((1., (0., .5, 0.)), (0., (0., 0., 0.)), (-2., (0., 0., 1/3))):
            plan = self.plan(a)
            command = self.command(plan, self.bound(plan))
            self.assertEqual(command.status, "candidate")
            np.testing.assert_allclose(command.control, wanted)
        self.assertEqual(command.stamp, self.current.stamp)
        self.assertEqual(command.source_sha256, self.current.source_sha256)

    def test_stale_pixel_session_plan_pose_and_deadline_do_not_actuate_model_command(self):
        plan = self.plan(1.)
        match = self.bound(plan)
        for bound in (replace(match, source_sha256="0"*64),
                      replace(match, low_snapshot_sha256="0"*64),
                      replace(match, stamp=FrameStamp("other", 45, 600_000))):
            output = self.command(plan, bound)
            self.assertEqual((output.status, output.control), ("stale_frame", (0., 0., 1.)))
        for other_plan in (self.plan(1., plan_id="already-replanned"), replace(plan, reference_pose=Pose2D(4., -4., 0.))):
            self.assertEqual(self.command(other_plan, match).status, "stale_plan")
        self.assertEqual(self.command(plan, match, now_s=10.06).status, "deadline_expired")
        self.assertEqual(self.command(plan, match, now_s=10.015).status, "invalid_timing")
        self.assertEqual(self.command(plan, None).status, "no_decision")

    def test_refuse_vetoed_infeasible_and_lateral_trajectory(self):
        plan = self.plan(1.)
        bound = self.bound(plan)
        selection = bound.decision.selection
        veto = replace(selection, assessments=(replace(selection.assessments[0], vetoed=True),))
        self.assertEqual(self.command(plan, replace(bound, decision=replace(bound.decision, selection=veto))).status,
                         "inadmissible")
        self.assertEqual(self.command(plan, bound, limits=KinematicLimits(.5, 20, .5, 20)).status, "inadmissible")
        invalid = self.plan(80.)
        self.assertEqual(self.command(invalid, self.bound(invalid)).status, "inadmissible")
        turn = self.plan(0., ydot=.05)
        self.assertEqual(self.command(turn, self.bound(turn)).status, "controller_scope")

    def test_receiver_rechecks_binding_and_deadline_after_control_roundtrip(self):
        plan = self.plan(1.)
        original = self.command(plan, self.bound(plan))
        stream = BytesIO()
        write_reply(stream, original)
        stream.seek(0)
        received = read_reply(stream)
        self.assertEqual(received, original)
        self.assertIsNone(read_reply(stream))
        key, digest = self.current.stamp, self.current.source_sha256
        self.assertEqual(resolve_reply(key, digest, received, received_s=10.04, deadline_s=10.05), original)
        self.assertEqual(resolve_reply(key, digest, received, received_s=10.06, deadline_s=10.05).status,
                         "deadline_expired")
        self.assertEqual(resolve_reply(key, "0"*64, received, received_s=10.04, deadline_s=10.05).status,
                         "stale_frame")
        self.assertEqual(resolve_reply(key, digest, None, received_s=10.04, deadline_s=10.05).status, "no_decision")
        tampered = stream.getvalue().replace(b'"control":[0.0,0.5,0.0]', b'"control":[0.0,0.7,0.0]')
        self.assertNotEqual(tampered, stream.getvalue())
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            read_reply(BytesIO(tampered))
        with self.assertRaises(ValueError):
            ControlReply(key, digest, "stale_frame", (0., .5, 0.))
        with self.assertRaises(ValueError):
            ControlReply(key, digest, "candidate", (-1., .5, 0.))


if __name__ == "__main__":
    unittest.main()
