from math import cos, radians, sin
from pathlib import Path
import tempfile
import unittest

import numpy as np

from carla_adapter import SensorHistory, _S, _build_rig
from carla_wire import CAMERA_MOUNTS, CAMERA_NAMES, CAMERA_SHAPE, FRAME_PERIOD_US, ControlReply, FrameStamp
from reactive_fixture_launch import fixture_options
from reactive_wire_world import (
    GOAL_X_M, MAX_TICKS, REAR_AXLE_IN_ACTOR_UE_M, ReactiveWireWorld, compare_control_effect, run_episode,
)


SESSION = "reactive.fixture"


class PhysicsAndCameraTest(unittest.TestCase):
    def test_pinhole_mount_centers_and_adapter_bgra_pixels(self):
        world = ReactiveWireWorld("pedestrian-crossing", session=SESSION)
        packet = world.observe()
        _, rig = _build_rig(REAR_AXLE_IN_ACTOR_UE_M)
        pairs = SensorHistory(session=SESSION, rear_axle_in_actor_ue_m=REAR_AXLE_IN_ACTOR_UE_M,
                              pinhole_verified=True).accept(packet)
        self.assertIsNone(pairs.previous)
        self.assertEqual(pairs.current.source_sha256, packet.sha256)
        self.assertEqual(tuple(view.calibration.name for view in pairs.current.high.views), CAMERA_NAMES)
        axle_x, axle_y, axle_z = REAR_AXLE_IN_ACTOR_UE_M
        for cal, (x, y, z, yaw), raw, delivered in zip(rig, CAMERA_MOUNTS, packet.bgra, pairs.current.high.views, strict=True):
            with self.subTest(camera=cal.name):
                a = radians(yaw)
                t = cal.ego_to_camera @ _S
                # Six unobstructed analytic rays from the corresponding actor
                # camera position must each land on that camera's principal point.
                point = (x - axle_x + 10 * cos(a), y - axle_y + 10 * sin(a), z - axle_z, 1)
                xyz = (t @ point)[:3]
                np.testing.assert_allclose(xyz, [0., 0., 10.], atol=1e-10)
                np.testing.assert_allclose(cal.intrinsic @ xyz / xyz[2], [800., 450., 1.], atol=1e-10)
                bgra = np.frombuffer(raw, dtype=np.uint8).reshape(CAMERA_SHAPE)
                self.assertTrue(np.all(bgra[..., 3] == 255))
                np.testing.assert_array_equal(delivered.rgb, bgra[..., 2::-1])

    def test_reply_binding_and_actuator_profile(self):
        world = ReactiveWireWorld("free-corridor", session=SESSION)
        packet = world.observe()
        with self.assertRaisesRegex(ValueError, "not bound"):
            world.apply_reply(packet, ControlReply(FrameStamp(SESSION, 1, 50_000), packet.sha256,
                                                   "candidate", (0., .2, 0.)))
        steer = ControlReply(packet.stamp, packet.sha256, "candidate", (.2, 0., 0.), allow_steering=True)
        with self.assertRaisesRegex(ValueError, "Steering requires"):
            world.apply_reply(packet, steer)
        self.assertEqual(world.ticks, 0)

        yaw_world = ReactiveWireWorld("free-corridor", session=SESSION, steering_calibration=(2.8, .45, .05, 15.))
        packet = yaw_world.observe()
        steer = ControlReply(packet.stamp, packet.sha256, "candidate", (.2, 0., 0.), allow_steering=True)
        self.assertEqual(yaw_world.apply_reply(packet, steer), 10)
        right = yaw_world.observe()
        self.assertEqual((right.stamp.frame, right.stamp.sim_us), (10, 500_000))
        self.assertGreater(right.navigation.pose_xyz_rpy_ue[1], 0.)
        self.assertGreater(right.navigation.pose_xyz_rpy_ue[5], 0.)
        self.assertGreater(right.navigation.motion_ue[3], 0.)
        self.assertNotEqual(right.bgra[0], packet.bgra[0])
        with self.assertRaisesRegex(ValueError, "not bound"):
            yaw_world.apply_reply(packet, steer)


class RealWireTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.free = run_episode("free-corridor", **fixture_options("advance", SESSION))
        cls.cross = run_episode("pedestrian-crossing", **fixture_options("advance", SESSION))
        cls.yield_then_resume = run_episode("pedestrian-crossing", **fixture_options("yield_then_resume", SESSION))
        cls.stop = run_episode("pedestrian-crossing", **fixture_options("stop", SESSION))

    def test_wire_bindings_clock_and_warmup_brake(self):
        for result in (self.free, self.cross, self.yield_then_resume, self.stop):
            with self.subTest(scene=result["scenario"], metrics=result["metrics"]):
                trace = result["trace"]
                self.assertIsNone(result["metrics"]["transport_or_binding_failure"])
                self.assertEqual(trace[0]["reply"]["status"], "no_decision")
                self.assertEqual(tuple(trace[0]["reply"]["control"]), (0., 0., 1.))
                self.assertEqual(trace[0]["applied_ticks"], 10)
                self.assertAlmostEqual(trace[0]["next_observation"]["pose_xyz_rpy_ue"][0], 3.25)
                for i, row in enumerate(trace):
                    obs, reply, after = row["observation"], row["reply"], row["next_observation"]
                    self.assertIsNone(row["retired_reason"])
                    for key in ("session", "frame", "sim_us", "source_sha256"):
                        self.assertEqual(reply[key], obs[key])
                    self.assertEqual(obs["sim_us"], i * 500_000)
                    self.assertEqual(obs["frame"], i * 10)
                    self.assertEqual(after["sim_us"] - obs["sim_us"], row["applied_ticks"] * FRAME_PERIOD_US)
                    self.assertTrue(1 <= row["applied_ticks"] <= 10)
                    if i + 1 < len(trace):
                        self.assertEqual(row["applied_ticks"], 10)
                        self.assertEqual(after, trace[i+1]["observation"])

    def test_end_to_end_progress_contact_and_stop_are_distinct(self):
        self.assertTrue(self.free["metrics"]["success"])
        self.assertGreaterEqual(self.free["metrics"]["progress_m"], GOAL_X_M)
        self.assertIsNone(self.free["metrics"]["crossing_trigger_us"])
        m = self.cross["metrics"]
        self.assertFalse(m["success"])
        self.assertEqual(m["termination"], "contact")
        self.assertEqual(m["first_contact_us"], 2_000_000)
        self.assertEqual(m["crossing_trigger_us"], 350_000)
        cautious = self.yield_then_resume["metrics"]
        self.assertTrue(cautious["success"])
        self.assertGreaterEqual(cautious["progress_m"], GOAL_X_M)
        self.assertIsNone(cautious["first_contact_us"])
        stop = self.stop["metrics"]
        self.assertFalse(stop["success"])
        self.assertIsNone(stop["first_contact_us"])
        self.assertEqual(stop["termination"], "time_limit")
        self.assertEqual(stop["elapsed_us"], MAX_TICKS * FRAME_PERIOD_US)
        self.assertGreater(stop["stationary_duration_us"], 4_000_000)
        self.assertEqual(stop["applied_candidate_replies"], 0)

    def test_first_different_reply_changes_comparable_pose_and_pixels(self):
        triplet = (self.cross, self.yield_then_resume, self.stop)
        self.assertEqual(len({result["initial_observation"]["source_sha256"] for result in triplet}), 1)
        self.assertEqual(len({result["trace"][1]["observation"]["source_sha256"] for result in triplet}), 1)
        proof = compare_control_effect(self.cross, self.yield_then_resume)
        self.assertEqual(proof["first_control_difference_us"], 500_000)
        self.assertEqual(proof["next_us"], [1_000_000, 1_000_000])
        self.assertTrue(proof["control_effect_proved"])
        self.assertEqual(proof["changed_cameras"], list(CAMERA_NAMES))
        x_a, x_b = (pose[0] for pose in proof["next_pose_xyz_rpy_ue"])
        self.assertAlmostEqual(x_a, 5.40625)
        self.assertAlmostEqual(x_b, 5.25)
        self.assertEqual(len(set(proof["next_pixel_sha256"])), 2)
        with self.assertRaisesRegex(ValueError, "did not start"):
            compare_control_effect(self.free, self.cross)

    def test_worker_failure_is_not_counted_as_a_policy_episode(self):
        result = run_episode("free-corridor", **fixture_options("missing_factory", SESSION))
        self.assertEqual(result["metrics"]["termination"], "transport_or_binding_failure")
        self.assertFalse(result["metrics"]["success"])
        self.assertEqual(result["metrics"]["elapsed_us"], 0)
        self.assertEqual(result["trace"][0]["applied_ticks"], 0)

    def test_stderr_ownership_is_separate_from_the_wire(self):
        # The optional harness sink mirrors the real worker's --trace-frames
        # and must be a caller-owned regular file (not a protocol stream).
        options = fixture_options("advance", SESSION)
        options["worker_argv"].append("--trace-frames")
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as workspace:
            path = Path(workspace) / "worker.stderr"
            with path.open("wb") as stream:
                result = run_episode("free-corridor", **options, stderr_file=stream)
                self.assertFalse(stream.closed)
            self.assertTrue(result["metrics"]["success"])
            self.assertIn(b"MV_FRAME_TRACE ", path.read_bytes())


if __name__ == "__main__":
    unittest.main()
