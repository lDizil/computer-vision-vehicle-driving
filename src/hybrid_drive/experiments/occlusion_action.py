"""Candidate-relative consequences of a physically observed blind side approach."""

from dataclasses import dataclass
from math import cos, sin

import numpy as np

from hybrid_drive.experiments.forward_zone import _dense_diagnostics
from hybrid_drive.fast.forecast_proposals import (
    _EGO_FRONT_M, _EGO_REAR_M, _EGO_WIDTH_M, _planning_profile_x,
)


# Measured actuator scope of the local test rig. Not qualified for CARLA/road.
_HOLD_S = .5
_REACTION_S = .5
_BRAKE_BOUND_MPS2 = 3.
_MIN_PREFERRED_MARGIN_M = .15


@dataclass(frozen=True)
class ShadowChoice:
    disposition: str
    preference: str | None = None
    baseline_margin_m: float | None = None
    preferred_margin_m: float | None = None


def _held_profile(candidate, motion):
    x = candidate.trajectory.poses
    if (candidate.trajectory.interval_s != _HOLD_S or np.any(np.abs(x[:, 1:]) > 1e-8)
            or x[0, 0] < 0 or np.any(np.diff(x[:, 0]) < -1e-8) or abs(motion.vy_mps) > .25
            or not 0 <= motion.vx_mps <= 20.):
        return None
    v = motion.vx_mps
    a = 2 * (float(x[0, 0]) - _HOLD_S * v) / (_HOLD_S * _HOLD_S)
    if not -6. - 1e-8 <= a <= 2. + 1e-8:
        return None
    a = min(2., max(-6., a))
    active = min(_HOLD_S, v / -a) if a < 0 else _HOLD_S
    return v,a,active


def first_step_stop_distance(candidate, motion, *, reserve_next_capture=False):
    """Bound distance after one held prototype command, reaction and fallback brake."""
    profile=_held_profile(candidate,motion)
    if profile is None:
        return None
    v,a,active=profile
    v1=max(0.,v+a*_HOLD_S)
    # A surface advisory may miss one scheduled observation while the scene
    # changes. Retain one extra tick before assuming braking can start.
    reserve=_REACTION_S+(_HOLD_S if reserve_next_capture else 0.)
    return active*v+.5*a*active**2+v1*reserve+v1**2/(2*_BRAKE_BOUND_MPS2)


def held_envelope_with_ramped_stop(candidate,motion):
    """Model the local actuator's reserve and reachable, jerk-ramped braking."""
    profile=_held_profile(candidate,motion)
    if profile is None:
        return None
    v,a,active=profile
    distance=v*active+.5*a*active**2
    v=max(0.,v+a*_HOLD_S)
    # Reserve one ordinary plus one missed capture without credit for any
    # negative acceleration. A stale positive command could still increase v.
    a=max(0.,a)
    reserve=_REACTION_S+_HOLD_S
    distance+=v*reserve+.5*a*reserve**2
    v+=a*reserve
    brake_time=np.array((_HOLD_S,))
    for _ in range(64):
        if v<=1e-8:
            return float(distance)
        ramp=float(_planning_profile_x(brake_time,v,-_BRAKE_BOUND_MPS2,a)[0])
        held=2.*(ramp-v*_HOLD_S)/_HOLD_S**2
        if not -6.-1e-8<=held<=2.+1e-8:
            return None
        a=min(2.,max(-6.,held))
        dt=min(_HOLD_S,v/-a) if a<0. else _HOLD_S
        distance+=v*dt+.5*a*dt**2
        v=max(0.,v+a*_HOLD_S)
    return None


def held_step_clear(candidate,motion,actors):
    profile=_held_profile(candidate,motion)
    if profile is None:
        return False
    v,a,active=profile
    t=np.linspace(0.,_HOLD_S,11)
    u=np.minimum(t,active)
    x=v*u+.5*a*u**2
    for actor in actors:
        angle=actor.yaw
        w,length,_=actor.size_wlh
        hx=(abs(cos(angle))*length+abs(sin(angle))*w)/2
        hy=(abs(sin(angle))*length+abs(cos(angle))*w)/2
        ox=actor.center_xyz[0]+t*actor.velocity_xy[0]
        oy=actor.center_xyz[1]+t*actor.velocity_xy[1]
        on_x=(np.minimum(ox[:-1],ox[1:])-hx<=x[1:]+_EGO_FRONT_M)&(
              np.maximum(ox[:-1],ox[1:])+hx>=x[:-1]-_EGO_REAR_M)
        on_y=(np.minimum(oy[:-1],oy[1:])-hy<=_EGO_WIDTH_M/2)&(
              np.maximum(oy[:-1],oy[1:])+hy>=-_EGO_WIDTH_M/2)
        if (on_x&on_y).any():
            return False
    return True


def future_stop_distances(candidate):
    """What-if reach, not additional poses offered to the controller."""
    points = candidate.trajectory.poses
    if candidate.trajectory.interval_s != _HOLD_S or np.any(np.abs(points[:, 1:]) > 1e-8):
        return None
    x = np.r_[0., points[:, 0]]
    if np.any(np.diff(x) < -1e-8):
        return None
    v = np.maximum(0., np.diff(x) / _HOLD_S) + _HOLD_S  # +a_max * dt/2
    return x[1:] + _REACTION_S * v + v**2 / (2 * _BRAKE_BOUND_MPS2)


def review_shadow_choice(ready, line, selected, eligible, *, held_only=False, ramped_stop=False):
    if ramped_stop and not held_only:
        raise ValueError('Ramped stopping is a held-command experiment')
    def stopping(candidate):
        if ramped_stop:
            return held_envelope_with_ramped_stop(candidate,ready.motion)
        return first_step_stop_distance(candidate,ready.motion,reserve_next_capture=held_only)
    first, = (c for c in ready.plan.candidates if c.candidate_id == selected)
    stop = stopping(first)
    if stop is None:
        return ShadowChoice('shadow_outside_controller_envelope')
    if line <= 0.:
        return ShadowChoice('shadow_boundary_no_longer_ahead')
    nominal = future_stop_distances(first)
    if nominal is None:
        return ShadowChoice('shadow_outside_controller_envelope')
    main_reach = stop if held_only else max(stop,float(nominal.max()))
    if main_reach <= line:
        return ShadowChoice('shadow_current_fast_within_envelope', baseline_margin_m=line-main_reach)

    dense = _dense_diagnostics(ready)
    road = getattr(ready.forecast, 'current_road', None)
    threshold = getattr(ready.forecast, 'onroad_probability', None)
    if dense is None or road is None or threshold is None:
        return ShadowChoice('shadow_missing_current_fast_support', baseline_margin_m=line-main_reach)

    feasible = []
    for c in ready.plan.candidates:
        name = c.candidate_id
        if name == selected or name not in eligible or dense[name].first_overlap_s is not None:
            continue
        within = stopping(c)
        if (within is None or line - within < _MIN_PREFERRED_MARGIN_M
                or not held_step_clear(c,ready.motion,ready.forecast.scene.boxes)):
            continue
        nominal = future_stop_distances(c)
        if nominal is None or (not held_only and line - float(nominal.max()) < _MIN_PREFERRED_MARGIN_M):
            continue
        # The footprint sweeps continuously between poses. Nominal zero
        # displacement cannot hide real travel during a held braking step.
        advance = max(float(c.trajectory.poses[-1,0]),within)
        if not _supported_swept_strip(road,threshold,advance):
            continue
        if c.trajectory.poses[0, 0] >= first.trajectory.poses[0, 0]:
            continue
        feasible.append((float(c.trajectory.poses[0, 0]), c.candidate_id, line-within))
    if not feasible:
        return ShadowChoice('shadow_no_supported_current_change', baseline_margin_m=line-main_reach)
    _, preference, margin = max(feasible)
    return ShadowChoice('shadow_cautious_nomination', preference, line-main_reach, margin)


def _supported_swept_strip(road, threshold, advance):
    if advance <= 0.:
        return True
    # The current footprint is already occupied. Verify every cell of the
    # newly swept region ahead of the nose, not a few samples at future poses.
    indices = tuple(road.grid.index(x,y) for x in (_EGO_FRONT_M,_EGO_FRONT_M+advance)
                    for y in (-_EGO_WIDTH_M/2,_EGO_WIDTH_M/2))
    if any(v is None for v in indices):
        return False
    rows,cols=zip(*indices,strict=True)
    sl=np.s_[min(rows):max(rows)+1,min(cols):max(cols)+1]
    return bool(road.known[sl].all() and (road.drivable[sl]>=threshold).all())
