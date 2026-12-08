"""Expand a measured Fast scene with causal constant-curvature candidates."""

from dataclasses import dataclass, replace
from hashlib import sha256
from math import atan2, cos, hypot, pi, remainder, sin, tau

import numpy as np

from hybrid_drive.contracts.planning import Candidate
from hybrid_drive.contracts.sensors import CameraSnapshot
from hybrid_drive.contracts.trajectory import Trajectory
from hybrid_drive.fast.forecast_proposals import (
    _BRAKING_REFINEMENT, _PROFILES, _SCORE_SUBSTEPS, _TOUCH_TOL_M, _ordered_objects, _planning_profile_x, ProposalDiagnostic,
)
from hybrid_drive.fast.pairwise_road_rank import rank_paired_road_candidates
from hybrid_drive.fast.scene_fast_runtime import FastSceneResult, ROAD_MARGIN
from hybrid_drive.geometry.rigid import invert_pose
from hybrid_drive.safety.timed_contact import _rotation, _separating_gap


_MAX_CURVATURE_M_INV = .25
_MIN_YAW_DELTA_RAD = .04
_MAX_CHORD_ANGLE_RESIDUAL_RAD = .15
_ARC_PROFILES = ('maintain','ease_off','brake')


@dataclass(frozen=True)
class TurnObservation:
    curvature_m_inv: float
    lookback_s: float
    chord_m: float
    heading_delta_rad: float


def observe_turn(previous: CameraSnapshot, current: CameraSnapshot) -> TurnObservation | None:
    """Infer signed constant curvature from past and present ego pose only."""
    dt = (current.ref_time_us-previous.ref_time_us)/1e6
    if not .35<=dt<=.65 or current.rig_id!=previous.rig_id or current.snapshot_id==previous.snapshot_id:
        return None
    old_to_now = invert_pose(current.ego_to_world) @ previous.ego_to_world
    dx,dy = -old_to_now[:2,3]
    delta = remainder(-atan2(old_to_now[1,0],old_to_now[0,0]),tau)
    chord = hypot(dx,dy)
    if dx<=0. or chord<.45 or abs(delta)<_MIN_YAW_DELTA_RAD or abs(delta)>pi/2:
        return None
    # The heading and displacement must describe one plausible arc, not a
    # sideways sensor jump or a rotation on the spot.
    if abs(remainder(atan2(dy,dx)+delta/2,tau))>_MAX_CHORD_ANGLE_RESIDUAL_RAD:
        return None
    k = 2*sin(delta/2)/chord
    if abs(k)>_MAX_CURVATURE_M_INV:
        return None
    return TurnObservation(k,dt,chord,delta)


class CurvedFast:
    """Reuse the visual heads; add turn-compatible choices to the same plan."""

    def __init__(self, base):
        self.base = base

    def __call__(self, current, previous) -> FastSceneResult:
        original = self.base(current,previous)
        turn = observe_turn(previous.snapshot,current.snapshot)
        if turn is None:
            return original
        return extend_scene(original,turn,self.base.road_threshold,motion=current.snapshot.motion)


def extend_scene(original: FastSceneResult, turn: TurnObservation, road_threshold: float, *, motion=None) -> FastSceneResult:
    old_plan = original.scene.plan
    source = {c.candidate_id:c for c in old_plan.candidates}
    if 'maintain' not in source:
        return original
    arcs = tuple(curved_candidate(source[name],turn) for name in _ARC_PROFILES if name in source)
    arcs = tuple(c for c in arcs if c is not None)
    if not arcs or len(arcs)+len(old_plan.candidates)>8:
        return original
    # A supported turn is the continuation of the observed motion. Any sampled
    # object conflict takes precedence, then the existing road comparison.
    pool = (*arcs,*old_plan.candidates)
    plan = replace(old_plan,plan_id='observed-turn:'+old_plan.plan_id,candidates=pool)
    diagnostics = (*curved_diagnostics(arcs,turn,original.scene.boxes,motion,maintain=source['maintain']),*original.base.diagnostics)
    order = sorted(range(len(pool)),key=lambda i:_priority(i,diagnostics[i]))
    ordered_plan = replace(plan,candidates=tuple(pool[i] for i in order))
    diagnostics = tuple(diagnostics[i] for i in order)
    scene = replace(original.scene,plan=ordered_plan)
    road = scene.road
    rank = rank_paired_road_candidates(
        ordered_plan.candidates,{d.candidate_id:d.first_overlap_s is None for d in diagnostics},road.drivable,road.known,road.grid,
        offroad_threshold=road_threshold-ROAD_MARGIN,onroad_threshold=road_threshold+ROAD_MARGIN,
    )
    base = replace(original.base,plan=ordered_plan,diagnostics=diagnostics,
                   all_candidates_overlap=all(d.first_overlap_s is not None for d in diagnostics),
                   forecast_hash=sha256((original.base.forecast_hash+ordered_plan.candidates_hash).encode()).hexdigest())
    return replace(original,scene=scene,base=base,paired_road=rank)


def curved_candidate(candidate, turn):
    poses = candidate.trajectory.poses
    if np.any(poses[:,1:]!=0.) or np.any(poses[:,0]<0.) or poses[-1,0]<.25:
        return None
    distance = poses[:,0]
    heading = turn.curvature_m_inv*distance
    if abs(heading[-1])>3*pi/4:
        return None
    return Candidate('turn-'+candidate.candidate_id,Trajectory(_arc_poses(distance,turn.curvature_m_inv),candidate.trajectory.interval_s))


def _arc_poses(distance,k):
    heading=k*distance
    x=distance*np.sinc(heading/pi)
    y=.5*k*distance**2*np.sinc(heading/(2*pi))**2
    return np.column_stack((x,y,heading))


def curved_diagnostics(arcs,turn,actors,motion,*,prefix='turn-', maintain=None):
    if not actors:
        return tuple(ProposalDiagnostic(c.candidate_id,None,None,0,()) for c in arcs)
    # Compare against the same sub-sample grid and motion as the straight
    # planner. A contact between stored poses must not disappear on a turn.
    trajectory=(maintain or arcs[0]).trajectory
    times=np.arange(trajectory.num_poses*_SCORE_SUBSTEPS+1)*(trajectory.interval_s/_SCORE_SUBSTEPS)
    speed=trajectory.poses[0,0]/trajectory.interval_s if motion is None else max(0.,motion.vx_mps)
    profiles=dict((*_PROFILES,*_BRAKING_REFINEMENT))
    observed=_ordered_objects(actors)
    centers=np.array([a.center_xyz[:2] for a in observed])[:,None,:]
    velocities=np.array([a.velocity_xy for a in observed])[:,None,:]
    positions=centers+velocities*times[None,:,None]
    axes=_rotation(np.array([a.yaw for a in observed]))
    extent=np.array([[a.size_wlh[1]/2,a.size_wlh[0]/2] for a in observed])
    diagnostics=[]
    for candidate in arcs:
        distance=_planning_profile_x(times,speed,profiles[candidate.candidate_id.removeprefix(prefix)],
                                     None if motion is None else motion.ax_mps2)
        poses=_arc_poses(distance,turn.curvature_m_inv)
        if not np.allclose(poses[_SCORE_SUBSTEPS::_SCORE_SUBSTEPS],candidate.trajectory.poses,atol=1e-10,rtol=0.):
            raise ValueError('Dense turn diagnostics must follow the actual proposal')
        gaps=_separating_gap(positions,axes,extent,poses)
        gaps[np.abs(gaps)<=_TOUCH_TOL_M]=0.
        diagnostics.append(_diagnostic(candidate.candidate_id,gaps,times,observed))
    return tuple(diagnostics)


def _diagnostic(name,gaps,times,actors):
    touching = gaps<=0.
    steps = np.flatnonzero(touching.any(axis=0))
    return ProposalDiagnostic(name,float(gaps.min()),float(times[steps[0]]) if len(steps) else None,len(steps),
                              tuple(a.object_id for a,hit in zip(actors,touching.any(axis=1),strict=True) if hit))


def _priority(index,row):
    if row.first_overlap_s is None:
        return (0,0,0.,0.,index)
    return (1,row.overlap_sample_count,-row.first_overlap_s,-row.min_axis_gap_m,index)
