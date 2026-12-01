"""A camera-only diagnostic for one bounded longitudinal step, not a permission."""

from dataclasses import dataclass
from functools import lru_cache
from math import ceil

import numpy as np

from hybrid_drive.contracts._validation import finite_real
from hybrid_drive.experiments.hybrid_replay import _LIMITS
from hybrid_drive.experiments.occlusion_action import _held_profile
from hybrid_drive.experiments.pace_visibility import (
    BinocularRays, _BLOCKED, _BOUNDARY_RETURN, _LOOK_THROUGH, _NEAR_FOCAL_PX,
    _UNSUPPORTED, _counts, _merge_ranges, _mutual_matches,
)
from hybrid_drive.experiments.stereo_screen import _DISPARITIES, _H, _W, _matcher
from hybrid_drive.fast.forecast_proposals import _EGO_FRONT_M, _EGO_REAR_M, _EGO_WIDTH_M
from hybrid_drive.safety.kinematics import check_kinematics


# Only the measured local plant: capture expiry and watchdog after a bounded hold.
_CAPTURE_AGE_S = .5
_HOLD_S = .5
_EMERGENCY_MPS2 = 6.
_MAX_PACE_MPS = 2.5
_WALK_MPS = 3.
_GRID_M = .20
_HEIGHTS_M = (.28, .62, 1.05)
_PAIR_NAMES = (('CAM_L0','CAM_F0'), ('CAM_F0','CAM_R0'))


@dataclass(frozen=True)
class StepEnvelope:
    travel_m: float
    time_from_capture_s: float

    def __post_init__(self):
        if not (0.<finite_real(self.travel_m,'swept advance')<=6.
                and 1.<=finite_real(self.time_from_capture_s,'stop horizon')<=2.):
            raise ValueError('Step exceeds the declared physics envelope')


def bounded_step_envelope(candidate, motion):
    """Worst travel if a previous command is held until issue and the watchdog then brakes.

    Only the lab's straight sampled plant has those timings and brake gains.
    Displacements are additional to the footprint at the captured pose.
    """
    held = _held_profile(candidate,motion)
    if held is None or held[0]>_MAX_PACE_MPS or not check_kinematics(candidate.trajectory,motion,_LIMITS).within_limits:
        return None
    speed, command, _ = held
    previous_max = max(0.,motion.ax_mps2)
    if previous_max>2.:
        return None
    before = speed*_CAPTURE_AGE_S+.5*previous_max*_CAPTURE_AGE_S**2
    at_issue = speed+previous_max*_CAPTURE_AGE_S
    duration = min(_HOLD_S,at_issue/-command) if command<0. else _HOLD_S
    during = at_issue*duration+.5*command*duration**2
    after = max(0.,at_issue+command*_HOLD_S)
    travel = before+during+after**2/(2.*_EMERGENCY_MPS2)
    if travel<=1.e-9:
        return None
    return StepEnvelope(float(travel),_CAPTURE_AGE_S+_HOLD_S+after/_EMERGENCY_MPS2)


def reach_samples(envelope):
    """Finite samples for the added front strip and possible nearby ingress.

    Unknown cells inside the dilated region remain unknown. The information is
    sampled, including height, so completeness is not continuous clearance.
    """
    edge = _EGO_FRONT_M+envelope.travel_m
    count = max(1,ceil(envelope.travel_m/_GRID_M))
    x = _EGO_FRONT_M+(np.arange(count)+.5)*envelope.travel_m/count
    half_width = _EGO_WIDTH_M/2.
    y = np.linspace(-half_width,half_width,11)
    front = _grid(x,y)
    radius = _WALK_MPS*envelope.time_from_capture_s
    along = np.arange(_EGO_FRONT_M-radius,edge+radius+_GRID_M,_GRID_M)
    across = np.arange(-half_width-radius,half_width+radius+_GRID_M,_GRID_M)
    around = _grid(along,across)
    px,py,_ = around.T
    dx = np.maximum(0.,np.maximum(_EGO_FRONT_M-px,px-edge))
    dy = np.maximum(0.,np.abs(py)-half_width)
    # The body already occupies this part of the footprint at capture in the plant.
    # Everything just outside its boundary still counts as a possible ingress.
    own_body = (px>-_EGO_REAR_M)&(px<_EGO_FRONT_M)&(np.abs(py)<half_width)
    samples = (~own_body)&((dx>0.)|(dy>0.))&(np.hypot(dx,dy)<=radius+_GRID_M/np.sqrt(2.))
    return front,around[samples]


def _grid(xs,ys):
    return np.stack(np.meshgrid(xs,ys,_HEIGHTS_M,indexing='ij'),axis=-1).reshape(-1,3)


@dataclass(frozen=True, eq=False)
class _RectifiedPair:
    basis: np.ndarray  # Columns: forward, left along the baseline, up.
    origin: tuple[float,float,float]
    baseline: float
    maps: tuple
    valid: tuple


@dataclass(frozen=True, eq=False)
class ObliqueRays:
    camera_names: tuple[str,str]
    geometry: _RectifiedPair
    rays: BinocularRays

    def classify(self,points):
        return self.rays.classify(points@self.geometry.basis)


def observe_oblique_rays(snapshot):
    """Measure two additional non-collinear baselines of the same installed cameras."""
    import cv2

    if np.linalg.norm(snapshot.ego_to_world[2,:2])>.06:
        return ()
    views = {v.calibration.name:v for v in snapshot.views}
    fields = []
    u,v = _rectified_pixels()
    greys = {}
    for pair in _PAIR_NAMES:
        if not set(pair)<=views.keys():
            continue
        l,r = (views[p] for p in pair)
        rig = _rectify_oblique(l.calibration,r.calibration)
        if rig is None:
            continue
        for name in pair:
            if name not in greys:
                greys[name] = cv2.cvtColor(views[name].rgb,cv2.COLOR_RGB2GRAY)
        left,right = (cv2.remap(greys[p],*m,cv2.INTER_LINEAR) for p,m in zip(pair,rig.maps,strict=True))
        dl = _matcher(0).compute(left,right).astype(np.float32)/16.
        dr = -_matcher(-_DISPARITIES).compute(right,left).astype(np.float32)/16.
        good_l = _mutual_matches(left,right,dl,dr,u-dl,v,rig.valid[0],rig.valid[1])
        good_r = _mutual_matches(right,left,dr,dl,u+dr,v,rig.valid[1],rig.valid[0])
        rays = BinocularRays.measured(snapshot,rig.origin,rig.baseline,
            np.where(good_l,dl,np.nan),np.where(good_r,dr,np.nan),focal=_NEAR_FOCAL_PX)
        fields.append(ObliqueRays(pair,rig,rays))
    return tuple(fields)


@lru_cache(maxsize=1)
def _rectified_pixels():
    return np.meshgrid(np.arange(_W,dtype=np.float32),np.arange(_H,dtype=np.float32))


@lru_cache(maxsize=8)
def _rectify_oblique(left,right):
    import cv2

    cams = left,right
    origins = tuple(-c.ego_to_camera[:3,:3].T@c.ego_to_camera[:3,3] for c in cams)
    left_axis = origins[0]-origins[1]
    baseline = float(np.linalg.norm(left_axis))
    if not .5<=baseline<=2.5:
        return None
    left_axis /= baseline
    mid = sum(c.ego_to_camera[2,:3] for c in cams)
    forward = mid-np.dot(mid,left_axis)*left_axis
    length = np.linalg.norm(forward)
    if length<.4:
        return None
    forward /= length
    up = np.cross(forward,left_axis)
    if up[2]<.75:
        return None
    basis = np.stack((forward,left_axis,up),axis=1)
    u,v = _rectified_pixels()
    f = _NEAR_FOCAL_PX
    rays = (np.stack((np.ones_like(u),-(u-(_W-1)/2)/f,-(v-(_H-1)/2)/f),axis=-1)@basis.T)
    maps, valid = [], []
    for camera in cams:
        q = rays@camera.ego_to_camera[:3,:3].T@camera.intrinsic.T
        with np.errstate(divide='ignore',invalid='ignore'):
            uv = q[...,:2]/q[...,[2]]
        represented = ((q[...,2]>1.e-6)&(uv[...,0]>=1)&(uv[...,0]<camera.width-2)
                       &(uv[...,1]>=1)&(uv[...,1]<camera.height-2))
        maps.append(cv2.convertMaps(np.where(represented[...,None],uv,-1.).astype(np.float32),None,cv2.CV_16SC2))
        valid.append(represented.astype(np.uint8))
    if any(not m.any() for m in valid):
        return None
    return _RectifiedPair(basis,tuple(map(float,origins[0]@basis)),baseline,tuple(maps),tuple(valid))


def summarize_point_visibility(points, frontal, oblique, *, snapshot):
    """Independent shapes are not independent statistical votes. A nearer return wins."""
    binding=(snapshot.content_sha256,snapshot.ref_time_us)
    if any((f.capture_sha256,f.frame_time_us)!=binding for f in (*frontal,*(p.rays for p in oblique))):
        raise ValueError('All range fields must come from the same current observation')
    names={frozenset(p.camera_names) for p in oblique}
    allowed={frozenset(p) for p in _PAIR_NAMES}
    if len(names)!=len(oblique) or not names<=allowed:
        raise ValueError('Each additional calibrated baseline must appear once')
    classic = np.full(len(points),_UNSUPPORTED,dtype=np.uint8)
    for field in frontal:
        classic = _merge_ranges(classic,field.classify(points))
    changed = classic.copy()
    confirmations = np.zeros(len(points),dtype=np.int16)
    if frontal:
        confirmations += classic==_LOOK_THROUGH  # Two scales on one baseline count once.
    for field in oblique:
        value = field.classify(points)
        confirmations += value==_LOOK_THROUGH
        changed = _merge_ranges(changed,value)
    return {'single_baseline':_counts(classic), 'combined':_counts(changed),
            'sampled_through_two_baselines':int(((changed==_LOOK_THROUGH)&(confirmations>=2)).sum()),
            'existing_negative_overridden':int((np.isin(classic,(_BLOCKED,_BOUNDARY_RETURN))&
                                                (changed==_LOOK_THROUGH)).sum())}
