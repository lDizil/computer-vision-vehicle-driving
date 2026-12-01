"""Dataset-independent sensor-to-decision path for paired experiments."""

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch

from hybrid_drive.contracts.motion import EgoMotion
from hybrid_drive.contracts.planning import CandidateSet
from hybrid_drive.contracts.sensors import CameraSnapshot
from hybrid_drive.experiments.hybrid_disagreement import bind_independent, replay_disagreement
from hybrid_drive.experiments.hybrid_metric_policy import decide_with_metric, sampled_actor_evidence
from hybrid_drive.experiments.hybrid_replay import CandidateEvidence, replay_plan
from hybrid_drive.fast.metric_bev import observed_planning_motion
from hybrid_drive.fast.scene_payload import FastScene
from hybrid_drive.neural.paired_scene_risk import RiskRequest
from hybrid_drive.neural.surround_features import route_surround_scene


class OutOfPlanningEnvelope(ValueError):
    """The frozen forward-only planner cannot model this ego motion."""


@dataclass(frozen=True)
class LiveComparison:
    plan: CandidateSet
    motion: EgoMotion
    scene: FastScene
    decisions: dict
    evidence: dict[str, CandidateEvidence]
    observer: dict | None


class LiveHybrid:
    """The observer loads higher resolution for this capture only on disagreement.

    This comparison executes offline virtual decision clocks. It does not
    certify that the measured result would arrive by a wall-clock deadline.
    Both resolutions must come from the same trusted raw frames. Capture
    metadata is cross-checked; a corrupted comparison package fails outright.
    """

    def __init__(self, encoder, fast, risk, language, observer):
        self.encoder = encoder
        self.fast = fast
        self.risk = risk
        self.language = language
        self.observer = observer

    @torch.no_grad()
    def compare(
        self, previous: CameraSnapshot, current: CameraSnapshot,
        independent_pair: Callable[[], tuple[CameraSnapshot, CameraSnapshot]],
    ) -> LiveComparison:
        if previous.snapshot_id == current.snapshot_id:
            raise ValueError("A capture cannot also be its own history")
        motion = observed_planning_motion(current, previous)
        if not -.1 <= motion.vx_mps <= 60:
            raise OutOfPlanningEnvelope("Forward speed is outside the frozen planner envelope")
        prior_features = self.encoder.encode(previous)

        def score_paths(features, fast_result):
            order = tuple(fast_result.paired_road.ordered)
            logits, = self.risk([RiskRequest(features, fast_result.scene, order)], self.language)
            return order, logits.detach().cpu().tolist()

        _, produced, (order, scores) = route_surround_scene(
            current, self.encoder, lambda features: self.fast(features, prior_features), score_paths,
        )
        scene = produced.scene
        candidates = {c.candidate_id:c for c in scene.plan.candidates}
        plan = replace(scene.plan, candidates=tuple(candidates[name] for name in order))
        diagnostics = {d.candidate_id:d for d in produced.base.diagnostics}
        evidence = {name:CandidateEvidence(score, diagnostics[name].first_overlap_s, diagnostics[name].min_axis_gap_m)
                    for name,score in zip(order, scores, strict=True)}
        motion = replace(motion,vx_mps=max(0.,motion.vx_mps))
        base = replay_plan(plan, motion, evidence)
        peer = None
        audit = None
        original = base["arms"]["fast"]
        prior_rule = base["arms"]["hybrid"]
        if base["arms"]["slow_unchecked"]["applied_veto_ids"]:
            before, now = independent_pair()
            _same_capture(previous, before)
            _same_capture(current, now)
            actors, audit = self.observer.observe(before, now)
            peer = bind_independent(plan, sampled_actor_evidence(plan, actors),
                                    reference_snapshot_id=now.snapshot_id, reference_time_s=now.ref_time_us/1e6)
            if prior_rule["applied_veto_ids"] and prior_rule["selected_id"] != original["selected_id"]:
                original = decide_with_metric(plan, motion, evidence, actors)["metric_joint"]
        roads = tuple((edge.winner_id, edge.right_id if edge.winner_id == edge.left_id else edge.left_id)
                      for edge in produced.paired_road.comparisons if edge.winner_id is not None)
        results = replay_disagreement(plan, motion, evidence, peer, road_preference_edges=roads)
        results["arms"]["metric_joint"] = original
        return LiveComparison(plan, motion, scene, results, evidence, audit)


def _same_capture(low: CameraSnapshot, high: CameraSnapshot) -> None:
    if (low.snapshot_id, low.rig_id, low.ref_time_us, low.timing, low.motion) != (
            high.snapshot_id, high.rig_id, high.ref_time_us, high.timing, high.motion):
        raise ValueError("Independent views must refer to the same observed reference")
    if not np.array_equal(low.ego_to_world, high.ego_to_world):
        raise ValueError("Independent reference pose differs from the shared camera bundle")
    for a,b in zip(low.views, high.views, strict=True):
        measured = b.calibration.resized(a.calibration.width, a.calibration.height)
        if (a.direction != b.direction or a.calibration.name != measured.name or a.capture_us != b.capture_us
                or not np.array_equal(a.calibration.ego_to_camera, measured.ego_to_camera)
                or not np.allclose(a.calibration.intrinsic, measured.intrinsic, rtol=0, atol=1e-9)):
            raise ValueError("Independent camera geometry or source timing changed")


def forecast_trace(scene: FastScene) -> dict:
    """Expose the explicit future scene consumed by the bound geometric priors."""
    road = scene.road
    return {
        "scope": "ego-frame metric forecast with retained road evidence, not future RGB",
        "road": {"grid":asdict(road.grid), "drivable":road.drivable.tolist(),
                 "lane_divider":road.lane_divider.tolist(), "camera_support":road.known.tolist()},
        "samples": [{"t_s":float(t), "boxes":[{
            "id": box.object_id, "center_xyz": [box.center_xyz[0]+float(t)*box.velocity_xy[0],
                box.center_xyz[1]+float(t)*box.velocity_xy[1], box.center_xyz[2]],
            "yaw":box.yaw, "size_wlh":list(box.size_wlh),
        } for box in scene.boxes]} for t in scene.plan.candidates[0].trajectory.times_s],
    }
