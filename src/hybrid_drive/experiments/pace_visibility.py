"""Positive binocular ray evidence for a candidate's stopping envelope.

This is a laboratory survey, not a control permission. A reciprocal match
estimates a return beyond or before a point; periodic texture can alias even
across both scales. This does not certify continuous free space.
"""

from dataclasses import dataclass
from math import atan2,ceil

import numpy as np

from hybrid_drive.experiments.hybrid_replay import _LIMITS
from hybrid_drive.experiments.live_hybrid import _same_capture
from hybrid_drive.experiments.occlusion_action import _held_profile, first_step_stop_distance
from hybrid_drive.experiments.stop_resume import (
    _MIN_CORRELATION, _MIN_UNIQUENESS, _PATCH, _Z_ALTERNATIVES, _similarity, same_wire_rgb,
)
from hybrid_drive.experiments.stereo_screen import _DISPARITIES, _FOCAL, _H, _W, _matcher, _patch_agreement, _rectify
from hybrid_drive.fast.forecast_proposals import _EGO_FRONT_M, _EGO_WIDTH_M
from hybrid_drive.safety.kinematics import check_kinematics


_UNSUPPORTED = 0
_BLOCKED = 1
_LOOK_THROUGH = 2
_BOUNDARY_RETURN = 3
_ATLAS_STEP_M = .25
_HEIGHTS_M = (.28,.62,1.05)
_DISPARITY_ALLOWANCE_PX = 1.
# At this optical scale the test rig's 1.65-m nose range maps to about
# 233 pixels, below the calibrated matching budget of 256.
_NEAR_FOCAL_PX = 240.
_RANGE_RESERVE_M = .15
_LOCAL_CROSSING_LIMIT_MPS = 3.
_MAX_ADVANCE_M = 12.


@dataclass(frozen=True)
class RayCounts:
    matched_beyond: int
    nearer_match: int
    unresolved: int

    @property
    def total(self):
        return self.matched_beyond+self.nearer_match+self.unresolved


@dataclass(frozen=True)
class PaceVisibility:
    capture_sha256: str
    frame_time_us: int
    plan_sha256: str
    candidate_id: str
    stopping_advance_m: float
    stop_time_s: float
    forward: RayCounts
    ingress: RayCounts
    ground_hypothesis_forward: int = 0
    ground_hypothesis_ingress: int = 0

    @property
    def all_samples_matched_beyond(self):
        """Match coverage on a finite lattice, not a clearance certificate."""
        return (self.forward.matched_beyond == self.forward.total and self.forward.total > 0
                and self.ingress.matched_beyond == self.ingress.total and self.ingress.total > 0)


@dataclass(frozen=True, eq=False)
class BinocularRays:
    capture_sha256: str
    frame_time_us: int
    left_origin: tuple[float,float,float]
    baseline_m: float
    focal_px: float
    # Positive disparity in each view; NaN means no locally matched ray.
    _left_disparity: bytes
    _right_disparity: bytes

    @classmethod
    def measured(cls,snapshot,origin,baseline,left,right,*,focal=_FOCAL):
        origin=tuple(map(float,origin))
        pair=tuple(np.asarray(d,dtype='<f4') for d in (left,right))
        if (len(origin)!=3 or not np.isfinite(origin).all() or not .5<=baseline<=4.
                or focal not in (_FOCAL,_NEAR_FOCAL_PX)
                or any(d.shape!=(_H,_W) for d in pair)):
            raise ValueError('Expected a bounded rectified disparity pair and calibrated baseline')
        return cls(snapshot.content_sha256,snapshot.ref_time_us,origin,float(baseline),float(focal),
                   *(d.tobytes() for d in pair))

    def classify(self,points):
        points=np.asarray(points,dtype=float)
        if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
            raise ValueError('Ray queries must be finite ego-frame xyz')
        disparity=tuple(np.frombuffer(d,dtype='<f4').reshape(_H,_W)
                        for d in (self._left_disparity,self._right_disparity))
        origins=(np.asarray(self.left_origin),
                 np.asarray(self.left_origin)-np.array((0.,self.baseline_m,0.)))
        both=tuple(_classify_view(points,origin,self.baseline_m,self.focal_px,disp)
                   for origin,disp in zip(origins,disparity,strict=True))
        result=np.full(len(points),_UNSUPPORTED,dtype=np.uint8)
        result[(both[0]==_BOUNDARY_RETURN)|(both[1]==_BOUNDARY_RETURN)]=_BOUNDARY_RETURN
        result[(both[0]==_BLOCKED)|(both[1]==_BLOCKED)]=_BLOCKED
        result[(both[0]==_LOOK_THROUGH)&(both[1]==_LOOK_THROUGH)]=_LOOK_THROUGH
        return result


def observe_binocular_rays(snapshot,*,near_range=False):
    """No detector priors, inferred maps, or fallback votes in the two readouts."""
    import cv2

    if np.linalg.norm(snapshot.ego_to_world[2,:2])>.06:
        return None
    ids={v.calibration.name:v for v in snapshot.views}
    if not {'CAM_L0','CAM_R0'}<=ids.keys():
        return None
    views=(ids['CAM_L0'],ids['CAM_R0'])
    focal=_NEAR_FOCAL_PX if near_range else _FOCAL
    rig=_rectify(*(v.calibration for v in views),focal=focal)
    if rig is None:
        return None
    left,right=tuple(cv2.remap(cv2.cvtColor(view.rgb,cv2.COLOR_RGB2GRAY),*maps,cv2.INTER_LINEAR)
                     for view,maps in zip(views,rig.maps,strict=True))
    dl=_matcher(0).compute(left,right).astype(np.float32)/16.
    dr=-_matcher(-_DISPARITIES).compute(right,left).astype(np.float32)/16.
    valid_l=_mutual_matches(left,right,dl,dr,rig.u-dl,rig.v,rig.valid[0],rig.valid[1])
    valid_r=_mutual_matches(right,left,dr,dl,rig.u+dr,rig.v,rig.valid[1],rig.valid[0])
    return BinocularRays.measured(snapshot,rig.origin,rig.baseline,
                                 np.where(valid_l,dl,np.nan),np.where(valid_r,dr,np.nan),focal=focal)


def _mutual_matches(a,b,disp,reverse,u,v,first_support,second_support):
    import cv2

    back=cv2.remap(reverse,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=-257.)
    represented=cv2.remap(second_support,u,v,cv2.INTER_NEAREST)>0
    textured,_=_patch_agreement(a,cv2.remap(b,u,v,cv2.INTER_LINEAR))
    return (disp>0.)&(disp<_DISPARITIES)&(np.abs(disp-back)<=1.)&(first_support>0)&represented&textured


def _classify_view(points,origin,baseline,focal,disparity):
    delta=points-origin
    forward=delta[:,0]
    q=forward>.1
    safe=np.where(q,forward,1.)
    u=np.rint((_W-1)/2-focal*delta[:,1]/safe)
    v=np.rint((_H-1)/2-focal*delta[:,2]/safe)
    in_view=q&(u>=1)&(u<_W-1)&(v>=1)&(v<_H-1)
    output=np.full(len(points),_UNSUPPORTED,dtype=np.uint8)
    indices=np.flatnonzero(in_view)
    if not len(indices):
        return output
    u,v=u[indices].astype(int),v[indices].astype(int)
    offsets=np.array((-1,0,1))
    neighbourhood=disparity[v[:,None,None]+offsets[None,:,None],u[:,None,None]+offsets[None,None,:]]
    valid=np.isfinite(neighbourhood)&(neighbourhood>_DISPARITY_ALLOWANCE_PX)
    farthest=focal*baseline/np.where(valid,neighbourhood-_DISPARITY_ALLOWANCE_PX,1.)
    nearest=focal*baseline/np.where(valid,neighbourhood+_DISPARITY_ALLOWANCE_PX,1.)
    reach=forward[indices,None,None]
    blocked=np.any(valid&(farthest<reach-_RANGE_RESERVE_M),axis=(1,2))
    unresolved=np.any(valid&(nearest<=reach+_RANGE_RESERVE_M),axis=(1,2))
    beyond=np.all(valid&(nearest>reach+_RANGE_RESERVE_M),axis=(1,2))
    output[indices[unresolved]]=_BOUNDARY_RETURN
    output[indices[blocked]]=_BLOCKED
    output[indices[beyond]]=_LOOK_THROUGH
    return output


def survey_candidate(ready,high,field,candidate_id,*,near_field=None,check_ground_hypothesis=False):
    """Report ray visibility for exactly one existing, executable straight candidate."""
    _same_capture(ready.current,high)
    if not same_wire_rgb(ready.current,high) or ready.motion!=high.motion:
        raise ValueError('Ray survey needs raw provenance and the actual held-command motion')
    fields=(field,) if near_field is None else (field,near_field)
    if any((f.capture_sha256,f.frame_time_us)!=(high.content_sha256,high.ref_time_us) for f in fields):
        raise ValueError('Stereo receipts must not be re-used on a different observation')
    selection=tuple(c for c in ready.plan.candidates if c.candidate_id==candidate_id)
    if not selection:
        raise ValueError('Surveyed candidate must be part of the current original plan')
    pose=high.ego_to_world
    expected=(float(pose[0,3]),float(pose[1,3]),atan2(pose[1,0],pose[0,0]))
    ref=ready.plan.reference_pose
    if (ready.plan.snapshot_id!=high.snapshot_id or ready.plan.t_ref_s!=high.ref_time_us/1e6
            or not np.allclose((ref.x,ref.y,ref.heading),expected,rtol=0.,atol=1e-8)):
        raise ValueError('Ray survey needs the original plan for this capture and reference pose')
    path,=selection
    profile=_held_profile(path,ready.motion)
    if profile is None or not check_kinematics(path.trajectory,ready.motion,_LIMITS).within_limits:
        return None
    v,a,_=profile
    end=max(0.,v+.5*a)
    stop_time=.5+1.+end/3.
    d=first_step_stop_distance(path,ready.motion,reserve_next_capture=True)
    if not 0.<d<=_MAX_ADVANCE_M:
        return None
    forward,ingress=stopping_lattice(d,_LOCAL_CROSSING_LIMIT_MPS*stop_time)
    def classify(points):
        status=field.classify(points)
        return status if near_field is None else _merge_ranges(status,near_field.classify(points))
    front,side=classify(forward),classify(ingress)
    ground_counts=[0,0]
    if check_ground_hypothesis:
        ground_counts=[int(_groundlike_ray_hypothesis(high,xyz[status==_UNSUPPORTED]).sum())
                       for xyz,status in ((forward,front),(ingress,side))]
    return PaceVisibility(high.content_sha256,high.ref_time_us,ready.plan.candidates_hash,candidate_id,
                          d,stop_time,_counts(front),_counts(side),*ground_counts)


def _merge_ranges(first,second):
    # The same two cameras at different rectification scales are not two
    # votes. One nearer measured return defeats an apparently farther match.
    blocked=(first==_BLOCKED)|(second==_BLOCKED)
    near=(first==_BOUNDARY_RETURN)|(second==_BOUNDARY_RETURN)
    far=(first==_LOOK_THROUGH)|(second==_LOOK_THROUGH)
    return np.select((blocked,near,far),(_BLOCKED,_BOUNDARY_RETURN,_LOOK_THROUGH),default=_UNSUPPORTED)


def _groundlike_ray_hypothesis(snapshot,points):
    """Test plane consistency without promoting it to a measured farther return.

    Limited alternative heights do not exclude an opaque textured surface at
    another height. Even a strong plane match can be an alias, so it remains
    a diagnostic for samples without reciprocal range, not measured visibility.
    """
    sides={v.calibration.name:v for v in snapshot.views}
    pair=sides['CAM_L0'],sides['CAM_R0']
    offsets=np.stack(np.meshgrid(_PATCH,_PATCH),axis=-1).reshape(-1,2)
    common=np.ones(len(points),dtype=bool)
    for view in pair:
        e=view.calibration.ego_to_camera
        origin=-e[:3,:3].T@e[:3,3]
        delta=points-origin
        downward=(delta[:,2]<-.15)&(points[:,2]>.15)&(delta[:,0]>.25)
        scale=origin[2]/np.where(downward,-delta[:,2],1.)
        hits=origin+scale[:,None]*delta
        represented=downward&(scale>1.05)&(hits[:,0]<=45.)&(np.abs(hits[:,1])<=16.)
        selected=np.flatnonzero(represented&common)
        common&=represented
        if not len(selected):
            break
        patch=(hits[selected,None,:2]+offsets).reshape(-1,2)
        score,valid=_similarity(*pair,patch,len(selected),z=0.)
        usable=valid&(score>=_MIN_CORRELATION)
        for z in _Z_ALTERNATIVES:
            alternative,visible=_similarity(*pair,patch,len(selected),z=z)
            usable&=visible&(score-alternative>=_MIN_UNIQUENESS)
        common[selected]&=usable
    return common


def stopping_lattice(advance,lateral_reach):
    # Fixed x step and origin; increasing the stopping distance can append
    # points but can never relocate earlier rows onto more favourable pixels.
    if not 0.<advance<=_MAX_ADVANCE_M or not 0.<lateral_reach<=24.:
        raise ValueError('Stopping lattice is outside the laboratory survey bound')
    x=_EGO_FRONT_M+(np.arange(ceil(advance/_ATLAS_STEP_M))+.5)*_ATLAS_STEP_M
    y=np.linspace(-_EGO_WIDTH_M/2,_EGO_WIDTH_M/2,9)
    sleeve=_EGO_WIDTH_M/2+(np.arange(ceil(lateral_reach/_ATLAS_STEP_M))+.5)*_ATLAS_STEP_M
    def coordinates(ys):
        return np.stack(np.meshgrid(x,ys,_HEIGHTS_M,indexing='ij'),axis=-1).reshape(-1,3)
    return coordinates(y),coordinates(np.r_[-sleeve[::-1],sleeve])


def _counts(status):
    return RayCounts(int((status==_LOOK_THROUGH).sum()),int((status==_BLOCKED).sum()),
                     int(((status==_UNSUPPORTED)|(status==_BOUNDARY_RETURN)).sum()))
