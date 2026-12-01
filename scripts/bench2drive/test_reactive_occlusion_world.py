from math import isclose
import unittest

import cv2
import numpy as np

from carla_adapter import _S, _ue_transform
from carla_wire import CAMERA_NAMES, CAMERA_SHAPE, FRAME_PERIOD_US, ControlReply
from hybrid_drive.geometry.rigid import invert_pose
from reactive_occlusion_world import OcclusionWireWorld
from reactive_wire_world import OBSERVATION_STRIDE_TICKS
from verify_reactive_occlusion import SESSION, pair_pixel_check, verify


class OcclusionVisibilityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def test_short_stock_has_hidden_prefix_and_reveals_before_contact(self):
        capture = pair_pixel_check("short", "stock")
        prefix, reveal = capture["prefix"], capture["first_difference"]
        self.assertEqual([row["sim_us"] for row in prefix], [0, 500_000, 1_000_000])
        self.assertEqual(reveal["sim_us"], 1_500_000)
        self.assertIn("CAM_F0", reveal["cameras"])

    def test_clear_control_starts_with_a_visible_actor_and_same_nav(self):
        occluded = OcclusionWireWorld("occluded-exit", session=SESSION, approach="long", camera_profile="near_stereo")
        clear = OcclusionWireWorld("clear-exit", session=SESSION, approach="long", camera_profile="near_stereo")
        hidden_start, clear_start = occluded.observe(), clear.observe()
        self.assertEqual(hidden_start.navigation, clear_start.navigation)
        self.assertIsNone(occluded.metrics()["first_visible_us"])
        self.assertEqual(clear.metrics()["first_visible_us"], 0)
        self.assertEqual(clear.metrics()["first_observed_visible_us"], 0)
        self.assertIn("CAM_F0", clear.metrics()["first_observed_visibility_cameras"])
        self.assertNotEqual(hidden_start.bgra[0], clear_start.bgra[0])


    def test_long_approach_has_the_same_textured_van_face_in_both_stereo_views(self):
        world = OcclusionWireWorld("occluded-exit", session=SESSION, approach="long", camera_profile="near_stereo")
        p = world.observe()
        world.apply_reply(p, ControlReply(p.stamp, p.sha256, "no_decision", (0., 0., 1.)))
        source = world.observe()
        self.assertEqual(source.stamp.sim_us, 500_000)
        ego_from_ue_world = invert_pose(_S @ _ue_transform(source.navigation.pose_xyz_rpy_ue) @ _S) @ _S
        y, z = np.meshgrid(np.linspace(-3.9, -1.75, 38), np.linspace(.20, 2.45, 38))
        face = np.stack((np.full_like(y, 30.50), y, z, np.ones_like(y)), axis=-1)
        patches = []
        for i in (1, 2):
            cal = world._rig[i]
            p_cam = face @ (cal.ego_to_camera @ ego_from_ue_world).T
            uvw = p_cam[..., :3] @ cal.intrinsic.T
            uv = (uvw[..., :2] / uvw[..., 2:]).astype(np.float32)
            bgra = np.frombuffer(source.bgra[i], np.uint8).reshape(CAMERA_SHAPE)
            face_grey = cv2.remap(bgra, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)[..., :3].mean(axis=-1)
            patches.append(face_grey.ravel())
        self.assertGreater(min(p.std() for p in patches), 15.)
        self.assertGreater(np.corrcoef(*patches)[0, 1], .9)


class OcclusionWireTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        result = verify("long", "near_stereo")
        cls.pair_capture = result["paired_capture"]
        cls.episodes = {(entry["branch"], entry["reference_control"]): entry for entry in result["episodes"]}

    def test_long_coast_observes_identically_until_first_reveal(self):
        prefix, reveal = self.pair_capture["prefix"], self.pair_capture["first_difference"]
        left = self.episodes["occluded-exit", "coast"]
        right = self.episodes["occluded-hold", "coast"]
        self.assertEqual(left["config"], right["config"])
        self.assertEqual([r["sim_us"] for r in prefix], list(range(0, 6_000_000, 500_000)))
        for verified, a, b in zip(prefix, left["trace"], right["trace"], strict=False):
            self.assertEqual(a["observation"], b["observation"])
            self.assertEqual(a["reply"], b["reply"])
            self.assertEqual(a["observation"]["source_sha256"], verified["wire_sha256"])
        self.assertEqual(reveal["sim_us"], 6_000_000)
        self.assertEqual(reveal["exit_first_visible_physics_us"], 5_900_000)
        self.assertEqual(reveal["cameras"], ("CAM_F0", "CAM_R0"))
        a, b = (entry["trace"][len(prefix)]["observation"] for entry in (left, right))
        self.assertEqual(a["pose_xyz_rpy_ue"], b["pose_xyz_rpy_ue"])
        self.assertEqual(a["motion_ue"], b["motion_ue"])
        self.assertEqual(tuple(n for n in CAMERA_NAMES if a["camera_sha256"][n] != b["camera_sha256"][n]), reveal["cameras"])
        self.assertEqual(a["source_sha256"], reveal["exit_wire_sha256"])
        self.assertEqual(b["source_sha256"], reveal["hold_wire_sha256"])

    def test_source_bound_real_controls_advance_ticks_and_pose(self):
        for episode in self.episodes.values():
            with self.subTest(branch=episode["branch"], control=episode["reference_control"]):
                trace = episode["trace"]
                self.assertIsNone(episode["metrics"]["transport_or_binding_failure"])
                self.assertEqual(trace[0]["reply"]["status"], "no_decision")
                self.assertEqual(trace[0]["reply"]["control"], (0., 0., 1.))
                self.assertTrue(isclose(trace[0]["next_observation"]["pose_xyz_rpy_ue"][0], 3.25))
                for i, row in enumerate(trace):
                    obs, reply, after = row["observation"], row["reply"], row["next_observation"]
                    self.assertIsNone(row["retired_reason"])
                    for key in ("session", "frame", "sim_us", "source_sha256"):
                        self.assertEqual(reply[key], obs[key])
                    self.assertEqual(obs["frame"], i * OBSERVATION_STRIDE_TICKS)
                    self.assertEqual(after["sim_us"] - obs["sim_us"], row["applied_ticks"] * FRAME_PERIOD_US)
                    self.assertTrue(1 <= row["applied_ticks"] <= OBSERVATION_STRIDE_TICKS)
                    if i + 1 < len(trace):
                        self.assertEqual(row["applied_ticks"], OBSERVATION_STRIDE_TICKS)
                        self.assertEqual(after, trace[i + 1]["observation"])

    def test_full_horizon_distinguishes_contact_goal_and_never_resuming(self):
        contact = self.episodes["occluded-exit", "coast"]["metrics"]
        self.assertEqual(contact["termination"], "contact")
        self.assertEqual(contact["first_contact_body"], "pedestrian")
        self.assertEqual(contact["first_contact_us"], 6_600_000)
        self.assertFalse(contact["success"])
        for branch, mode in (("occluded-hold", "coast"), ("occluded-exit", "approach-yield-proceed"),
                             ("occluded-hold", "approach-yield-proceed")):
            episode = self.episodes[branch, mode]
            m = episode["metrics"]
            self.assertTrue(m["success"])
            self.assertGreaterEqual(m["progress_m"], episode["config"]["goal_x_m"])
            self.assertIsNone(m["first_contact_us"])
            self.assertLess(m["elapsed_us"], m["deadline_us"])
        stop = self.episodes["occluded-exit", "stop"]["metrics"]
        self.assertEqual(stop["termination"], "time_limit")
        self.assertFalse(stop["success"])
        self.assertIsNone(stop["first_contact_us"])
        self.assertEqual(stop["elapsed_us"], stop["deadline_us"])
        self.assertLess(stop["progress_m"], 6.0)

    def test_cautious_policy_waits_at_a_fixed_pose_for_real_visual_exit(self):
        exit = self.episodes["occluded-exit", "approach-yield-proceed"]
        hold = self.episodes["occluded-hold", "approach-yield-proceed"]
        observed_us = exit["metrics"]["first_observed_visible_us"]
        self.assertEqual(observed_us, 6_500_000)
        for t in (6_000_000, observed_us, 7_000_000):
            exit_obs, hold_obs = (e["trace"][t // 500_000]["observation"] for e in (exit, hold))
            self.assertEqual(exit_obs["pose_xyz_rpy_ue"], hold_obs["pose_xyz_rpy_ue"])
            self.assertEqual(exit_obs["motion_ue"][0], 0.)
            self.assertEqual(exit_obs["pixel_sha256"] == hold_obs["pixel_sha256"], t < observed_us)
        self.assertEqual(hold["trace"][8_000_000 // 500_000]["reply"]["control"], (0., 1., 0.))
        self.assertEqual(exit["trace"][8_000_000 // 500_000]["reply"]["control"], (0., 0., 1.))
        self.assertEqual(exit["trace"][8_500_000 // 500_000]["reply"]["control"], (0., 1., 0.))


if __name__ == "__main__":
    unittest.main()
