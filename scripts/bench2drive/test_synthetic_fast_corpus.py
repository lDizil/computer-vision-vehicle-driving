"""CPU-only contracts for the local synthetic Fast pilot."""

from dataclasses import replace
from math import hypot
from time import perf_counter
from unittest import TestCase, main

import numpy as np
import torch

from carla_adapter import _build_rig
from carla_wire import CAMERA_NAMES
from hybrid_drive.contracts.sensors import SURROUND_ORDER, TimingBasis
from hybrid_drive.fast.metric_bev import BevGrid, temporal_bev
from hybrid_drive.fast.metric_forecast import raster_targets
from hybrid_drive.neural.surround_features import SurroundFeatures
from synthetic_fast_corpus import (
    DT_S, MIN_VISIBLE_PIXELS, SPLIT_LIMITS, _labels, _make_scene, _snapshot, make_example,
)


class CorpusSmoke(TestCase):
    def test_exact_repeat_and_physical_pair(self):
        previous, current, labels = make_example("TrAiN", 2)
        earlier_again, current_again, labels_again = make_example("train", 2)
        self.assertEqual(previous.content_sha256, earlier_again.content_sha256)
        self.assertEqual(current.content_sha256, current_again.content_sha256)
        self.assertEqual(labels, labels_again)
        self.assertEqual(current.ref_time_us - previous.ref_time_us, 500_000)
        self.assertNotEqual(previous.views[0].pixels_sha256, current.views[0].pixels_sha256)
        rig_id, rig = _build_rig((-1.35, 0., -.2), "near_stereo")
        for snapshot in (current, previous):
            self.assertEqual(snapshot.rig_id, rig_id)
            self.assertIs(snapshot.timing, TimingBasis.SOURCE_ASSOCIATION)
            self.assertEqual(tuple(v.direction for v in snapshot.views), SURROUND_ORDER)
            self.assertEqual(tuple(v.calibration.name for v in snapshot.views), CAMERA_NAMES)
            for v, native in zip(snapshot.views, rig, strict=True):
                low = native.resized(384, 216)
                self.assertEqual(v.rgb.shape, (216, 384, 3))
                self.assertEqual(v.rgb.dtype, np.uint8)
                np.testing.assert_array_equal(v.calibration.intrinsic, low.intrinsic)
                np.testing.assert_array_equal(v.calibration.ego_to_camera, low.ego_to_camera)
        velocity = (current.ego_to_world[:2, 3] - previous.ego_to_world[:2, 3]) / DT_S
        local_v = current.ego_to_world[:2, :2].T @ velocity
        np.testing.assert_allclose(local_v, (current.motion.vx_mps, current.motion.vy_mps), atol=1e-12)

    def test_visible_pixels_after_depth_and_crop(self):
        scene = _make_scene("train", 4)
        current, covered = _snapshot(scene, 0.)
        blocker, pedestrian = scene.actors
        self.assertGreaterEqual(covered[:, 0].max(), MIN_VISIBLE_PIXELS)
        self.assertFalse(covered[:, 1].any())
        self.assertEqual([b["instance_id"] for b in _labels(scene, current, covered)["boxes"]], [blocker.instance_id])
        uncovered = replace(scene, actors=(pedestrian,))
        clear, pixels = _snapshot(uncovered, 0.)
        self.assertGreater(pixels[:, 0].max(), MIN_VISIBLE_PIXELS)
        self.assertEqual(_labels(uncovered, clear, pixels)["boxes"][0]["instance_id"], pedestrian.instance_id)

        emerging = _make_scene("train", 85)
        _, earlier = _snapshot(emerging, -DT_S)
        now, pixels = _snapshot(emerging, 0.)
        self.assertLess(earlier[:, 1].max(), MIN_VISIBLE_PIXELS)
        self.assertGreaterEqual(pixels[:, 1].max(), MIN_VISIBLE_PIXELS)
        self.assertEqual((pixels[:, 1] > 0).sum(), 1)
        self.assertEqual(len(_labels(emerging, now, pixels)["boxes"]), 2)

        distant = _make_scene("train", 8)
        observation, pixels = _snapshot(distant, 0.)
        self.assertGreater(pixels.max(), 0)
        self.assertLess(pixels.max(), MIN_VISIBLE_PIXELS)
        self.assertEqual(_labels(distant, observation, pixels)["boxes"], [])

    def test_forecast_in_current_axes_and_real_bev_coverage(self):
        scene = _make_scene("train", 2)
        prev, current, labels = make_example("train", 2)
        [box] = labels["boxes"]
        [actor] = scene.actors
        self.assertEqual(box["size_wlh"], actor.wlh)
        pose = current.ego_to_world
        for key, dt in (("center", 0.), ("future_center", DT_S)):
            self.assertIsNotNone(box[key])
            world_xyz = pose[:3, :3] @ box[key] + pose[:3, 3]
            np.testing.assert_allclose(world_xyz, (*actor.position(dt), actor.wlh[2] / 2), atol=1e-11)
        v = (np.array(box["future_center"]) - box["center"])[:2] / DT_S
        self.assertGreater(hypot(*v), .5)

        feature_maps = torch.zeros(1, 6, 8, 3, 5)
        past_maps, present_maps = (
            SurroundFeatures(s, "smoke-only", feature_maps, tuple(view.calibration for view in s.views))
            for s in (prev, current)
        )
        grid = BevGrid()
        _, supported = temporal_bev(present_maps, past_maps, grid)
        positive, moving, targets = raster_targets(labels, supported.numpy(), grid)
        row, col = grid.index(*box["center"][:2])
        self.assertTrue(positive[row, col] and moving[row, col])
        self.assertEqual(positive.sum(), 1)
        np.testing.assert_allclose(targets[8:10, row, col] * 8, v, atol=1e-6)

        static_scene = _make_scene("train", 1)
        self.assertTrue(all(abs(a.xy[1]) > 1.78 for a in static_scene.actors))
        static, pixels = _snapshot(static_scene, 0.)
        [stationary] = _labels(static_scene, static, pixels)["boxes"]
        self.assertEqual(stationary["center"], stationary["future_center"])

        unknown_scene = replace(scene, actors=(replace(actor, future_known=False),))
        unknown, pixels = _snapshot(unknown_scene, 0.)
        unknown_labels = _labels(unknown_scene, unknown, pixels)
        self.assertIsNone(unknown_labels["boxes"][0]["future_center"])
        unknown_positive, unknown_motion, _ = raster_targets(unknown_labels, supported.numpy(), grid)
        self.assertTrue(unknown_positive[row, col])
        self.assertFalse(unknown_motion.any())
        self.assertEqual(tuple(v.pixels_sha256 for v in current.views), tuple(v.pixels_sha256 for v in unknown.views))

    def test_empty_and_directional_decoys(self):
        _, _, empty = make_example("train", 0)
        self.assertFalse(_make_scene("train", 0).actors)
        self.assertEqual(empty["boxes"], [])
        for index, key in ((6, "forward_near"), (7, "rear_near")):
            scene = _make_scene("train", index)
            now, pixels = _snapshot(scene, 0.)
            self.assertEqual(scene.kind, key)
            self.assertEqual(len(_labels(scene, now, pixels)["boxes"]), 1)
            visible, opposite = (pixels[:3], pixels[3:]) if index == 6 else (pixels[3:], pixels[:3])
            self.assertGreaterEqual(visible.max(), MIN_VISIBLE_PIXELS)
            self.assertFalse(opposite.any())

    def test_split_isolation_and_metadata_does_not_change_rgb(self):
        # Use a spare TEST index, outside the 24 scored by the recipe.
        records = [make_example(split, 26 if split == "test" else 2) for split in SPLIT_LIMITS]
        ids = {labels["boxes"][0]["instance_id"] for _, _, labels in records}
        hashes = {current.views[0].pixels_sha256 for _, current, _ in records}
        self.assertEqual(len(ids), 3)
        self.assertEqual(len(hashes), 3)
        for split, limit in SPLIT_LIMITS.items():
            with self.assertRaises(ValueError):
                make_example(split, limit)
        scene = _make_scene("train", 2)
        renamed = replace(scene, key="label-private", actors=tuple(replace(a, instance_id="other") for a in scene.actors))
        original = records[0][1]
        new, _ = _snapshot(renamed, 0.)
        self.assertEqual(tuple(v.pixels_sha256 for v in original.views), tuple(v.pixels_sha256 for v in new.views))
        self.assertNotEqual(original.content_sha256, new.content_sha256)


if __name__ == "__main__":
    torch.set_num_threads(1)
    started = perf_counter()
    result = main(exit=False).result
    print(f"Corpus smoke wall time: {perf_counter() - started:.2f} s")
    raise SystemExit(not result.wasSuccessful())
