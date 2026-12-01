"""Review an early occupied-zone hypothesis against only recent observations."""

from dataclasses import dataclass, replace
from math import atan2, cos, hypot, sin

import numpy as np

from hybrid_drive.experiments.anchor_visibility import unresolved_anchor_boxes
from hybrid_drive.experiments.camera_reobservation import CameraReobservation, localized_region, reobserve_actor
from hybrid_drive.fast.forecast_proposals import _EGO_FRONT_M, _EGO_REAR_M, _EGO_WIDTH_M
from hybrid_drive.fast.pairwise_road_rank import _footprint_sample
from hybrid_drive.fast.road_candidate_rank import _road
from hybrid_drive.fast.scene_fast_runtime import ROAD_MARGIN
from hybrid_drive.geometry.rigid import invert_pose
from hybrid_drive.safety.physical_track_agreement import _visible_height
from hybrid_drive.safety.timed_contact import _rotation, measure_timed_contacts


@dataclass(frozen=True)
class ZoneReview:
    disposition: str
    actor_id: str | None = None
    camera: CameraReobservation | None = None
    preference: str | None = None


def review_contact_zone(ready, event, selected, eligible, times_window, camera_history, *, contact_margin, clearance):
    """The old estimate points to a zone; neither its actor ID nor its paths are reused."""
    plan, current = ready.plan, ready.current
    boxes = ready.forecast.scene.boxes
    if not boxes:
        return ZoneReview('zone_no_current_actors')

    contacts = measure_timed_contacts(plan, boxes)
    times = np.asarray(contacts.times_s)
    start, end = times_window
    in_window = (times >= start) & (times <= end)
    if not in_window.any():
        return ZoneReview('zone_outside_fresh_horizon')

    # ForwardRiskEstimator brackets its first half-second contact sample by +/- .25 s.
    anchor = min(event.risk_start_s + .25, event.risk_end_s) - event.source_t_s
    zone_xy = np.asarray(event.track.center[:2]) + anchor * np.asarray(event.track.velocity[:2])
    radius = hypot(*event.track.size_wlh[:2]) / 2
    to_world = current.ego_to_world
    before = contacts.gaps[contacts.candidate_ids.index(selected)]
    pending = frozenset(unresolved_anchor_boxes(contacts, boxes, current))

    supporting = []
    for actor in boxes:
        i = contacts.actor_ids.index(actor.object_id)
        if actor.object_id in pending or not _visible_height(actor):
            continue
        risky = in_window & (before[i] <= -contact_margin)
        if not risky.any():
            continue
        xyz = np.asarray(actor.center_xyz) + times[risky, None] * (*actor.velocity_xy, 0.)
        points = xyz @ to_world[:3, :3].T + to_world[:3, 3]
        if (np.linalg.norm(points[:, :2] - zone_xy, axis=1) <= radius).any():
            supporting.append(actor)
    if not supporting:
        return ZoneReview('zone_no_current_overlap')
    if len(supporting) != 1:
        return ZoneReview('zone_ambiguous_current_overlap')

    actor, = supporting
    recent = camera_history[-3:]
    if (len(recent) != 3 or recent[-1].content_sha256 != current.content_sha256
            or recent[0].ref_time_us / 1e6 < event.source_t_s):
        return ZoneReview('zone_missing_fresh_observations', actor.object_id)
    camera = _camera_confirmation(actor, current, recent, boxes)
    if camera.actor_id != actor.object_id:
        return ZoneReview('zone_visual_motion_unconfirmed', actor.object_id, camera)

    dense = _dense_diagnostics(ready)
    if dense is None:
        return ZoneReview('zone_missing_dense_fast_evidence', actor.object_id, camera)
    fast_diagnostic = dense[selected]
    fresh_road = getattr(ready.forecast, 'current_road', None)
    threshold = getattr(ready.forecast, 'onroad_probability', None)
    if fresh_road is None or threshold is None:
        return ZoneReview('zone_missing_current_road_evidence', actor.object_id, camera)
    grid = _road(fresh_road.drivable, fresh_road.known, fresh_road.grid, threshold - 2*ROAD_MARGIN, threshold)
    road = ready.forecast.paired_road
    reference = road.assessments[selected]
    road_objections = {c.right_id if c.left_id == selected else c.left_id for c in road.comparisons
                       if c.winner_id == selected}
    supported_actor = frozenset((actor.object_id,))
    actor_index = contacts.actor_ids.index(actor.object_id)
    best = None
    for candidate in plan.candidates:
        name = candidate.candidate_id
        if name == selected or name not in eligible or name in road_objections:
            continue
        if _dense_objection(fast_diagnostic, dense[name], actor.object_id):
            continue
        assessment = road.assessments[name]
        if (assessment.offroad_samples > reference.offroad_samples
                or assessment.unknown_samples > reference.unknown_samples
                or (assessment.first_offroad_s is not None
                    and (reference.first_offroad_s is None or assessment.first_offroad_s < reference.first_offroad_s))):
            continue
        alt = contacts.gaps[contacts.candidate_ids.index(name)]
        if (alt[actor_index, 1:] < clearance).any() or (alt[:, in_window] <= 0.).any():
            continue
        poses = candidate.trajectory.poses
        if any((cell := _footprint_sample(*pose, grid)).offroad or cell.unknown for pose in poses):
            continue
        if end > times[-1] and (end - times[-1] > candidate.trajectory.interval_s
                or not _stops_outside_zone(poses, to_world, zone_xy, radius, clearance)
                or not _stopped_tail_clear(poses[-1], boxes, times[-1], end, clearance)):
            continue
        pair = contacts.compare(selected, name, supported_actor, unlocalized_at_anchor=pending)
        if pair.introduced or pair.prolonged_initial_contact or pair.deepened_contact or pair.unresolved_initial_contact:
            continue
        rank = contacts.residual_risk(name, frozenset(contacts.actor_ids), pending)
        if best is None or rank < best[0]:
            best = rank, name
    if best is None:
        return ZoneReview('zone_no_supported_fresh_change', actor.object_id, camera)
    return ZoneReview('zone_confirmed', actor.object_id, camera, best[1])


def _dense_diagnostics(ready):
    base = getattr(ready.forecast, 'base', None)
    if base is None or base.plan.candidates_hash != ready.forecast.scene.plan.candidates_hash:
        return None
    originals = {c.candidate_id: c for c in base.plan.candidates}
    names = tuple(c.candidate_id for c in ready.plan.candidates)
    if set(names) != originals.keys():
        return None
    reordered = replace(base.plan, candidates=tuple(originals[name] for name in names))
    if reordered.candidates_hash != ready.plan.candidates_hash:
        return None
    diagnostics = {d.candidate_id: d for d in base.diagnostics}
    return diagnostics if len(base.diagnostics) == len(names) and diagnostics.keys() == originals.keys() else None


def _dense_objection(before, alt, confirmed_actor):
    # Fast checks 0.125 s substeps. An overlap can be missed
    # completely by the 0.5 s zone grid, even for the geometrically confirmed actor.
    if alt.first_overlap_s is None:
        return False
    return (confirmed_actor in alt.overlapping_object_ids
            or not set(alt.overlapping_object_ids) <= set(before.overlapping_object_ids)
            or alt.overlap_sample_count > before.overlap_sample_count
            or before.first_overlap_s is None or alt.first_overlap_s < before.first_overlap_s
            or alt.min_axis_gap_m < before.min_axis_gap_m)


def _camera_confirmation(actor, current, recent, boxes):
    """Use a new three-exposure motion witness, not old appearance or a texture-only crop."""
    oldest = recent[0]
    elapsed = (current.ref_time_us - oldest.ref_time_us) / 1e6
    if (not 0. < elapsed <= 1.2 or any(s.rig_id != current.rig_id for s in recent)
            or not oldest.ref_time_us < recent[1].ref_time_us < current.ref_time_us):
        return CameraReobservation('invalid_fresh_history')
    transform = invert_pose(oldest.ego_to_world) @ current.ego_to_world
    old_xyz = np.asarray(actor.center_xyz) - elapsed * np.array((*actor.velocity_xy, 0.))
    old_xyz = transform[:3, :3] @ old_xyz + transform[:3, 3]
    direction = transform[:3, :3] @ np.array((cos(actor.yaw), sin(actor.yaw), 0.))
    past_actor = replace(actor, center_xyz=tuple(map(float, old_xyz)), yaw=atan2(direction[1], direction[0]))
    seed = localized_region(past_actor, oldest)
    if seed is None:
        return CameraReobservation('no_fresh_visual_seed')
    # Both hashes are for the same canonical-resolution pixels here.
    seed = replace(seed, tracking_rgb_sha256=seed.rgb_sha256)
    return reobserve_actor(seed, oldest.content_sha256, current, actor.size_wlh, recent, boxes)


def _stops_outside_zone(poses, to_world, zone_xy, radius, clearance):
    # A shorter fresh horizon may not "repair" the risk by moving it past
    # the last point: require the represented alternative to stop outside.
    if len(poses) < 2 or not np.allclose(poses[-2], poses[-1], rtol=0., atol=1e-6):
        return False
    # Enclose the ego body in a disk about the rear axle. The segment test
    # also rejects a path that goes through the zone before stopping.
    centers = np.vstack(([0., 0.], poses[:, :2])) @ to_world[:2, :2].T + to_world[:2, 3]
    starts, steps = centers[:-1], np.diff(centers, axis=0)
    lengths = np.einsum('ij,ij->i', steps, steps)
    alpha = np.einsum('ij,ij->i', zone_xy - starts, steps) / np.where(lengths > 0., lengths, 1.)
    nearest = starts + np.clip(alpha, 0., 1.)[:, None] * steps
    body_radius = hypot(max(_EGO_FRONT_M, _EGO_REAR_M), _EGO_WIDTH_M / 2)
    return bool((np.linalg.norm(nearest - zone_xy, axis=1) > radius + body_radius + clearance).all())

def _stopped_tail_clear(pose, boxes, begin, end, clearance):
    """The stationary continuation is a guard hypothesis, not a control action."""
    ego_axes = _rotation(pose[2])
    ego_center = pose[:2] + (_EGO_FRONT_M - _EGO_REAR_M) / 2 * ego_axes[0]
    ego_half = np.array(((_EGO_FRONT_M + _EGO_REAR_M) / 2, _EGO_WIDTH_M / 2))
    bounds = np.array([[begin], [end]])
    for actor in boxes:
        width, length, _ = actor.size_wlh
        actor_axes = _rotation(actor.yaw)
        axes = np.vstack((ego_axes, actor_axes))
        support = np.abs(axes @ ego_axes.T) @ ego_half
        support += np.abs(axes @ actor_axes.T) @ (length / 2, width / 2)
        offsets = np.asarray(actor.center_xyz[:2]) + bounds * actor.velocity_xy - ego_center
        projected = offsets @ axes.T
        # Requiring one separating axis for the whole interval is conservative:
        # its signed separation varies linearly over this constant-velocity tail.
        radius = support + clearance
        if not ((projected.min(axis=0) > radius) | (projected.max(axis=0) < -radius)).any():
            return False
    return True
