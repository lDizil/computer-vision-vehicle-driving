"""Causal multi-baseline evidence about a Fast box's opaque-core hypothesis.

This geometry probe tests a farther plane against the sampled opaque core.
A finite photometric sweep can miss tilted and texture-ambiguous alternatives;
matching is not a deletion, a motion permission, or proof of a free corridor.
"""

from dataclasses import dataclass
from math import cos, sin

import numpy as np

from hybrid_drive.fast.forecast_proposals import ForecastObject
from hybrid_drive.geometry.rigid import invert_pose
from hybrid_drive.safety.timed_contact import actor_fingerprint


_PATCH_SPAN_M = .28
_GROUND_STEP_M = .35
_RANGE_LIMIT_M = 12.
_SWEEP_PX_STEP = .72
_MAX_HYPOTHESES = 850
_MIN_TEXTURE = 3.
_MIN_MATCH = .87
_MIN_MARGIN = .075
_MAX_TARGETS_PER_VIEW = 12


@dataclass(frozen=True)
class FarPlaneMatch:
    reference_camera: str
    other_current_camera: str
    other_camera: str
    other_is_previous: bool
    floor_point_xyz: tuple[float, float, float]
    crossing_height_m: float
    match_lower: float
    best_near_rival: float
    layers_checked: int


@dataclass(frozen=True)
class BoxReobservation:
    box_id: str
    box_sha256: str
    capture_sha256: str
    previous_sha256: str
    capture_us: int
    eligible_targets: int
    checked_targets: int
    unresolved_range: int
    ambiguous_far_matches: int
    samples: tuple[FarPlaneMatch, ...]

    @property
    def has_sampled_far_match(self):
        return bool(self.samples)


@dataclass(frozen=True, eq=False)
class _View:
    name: str
    previous: bool
    origin: np.ndarray
    project: np.ndarray
    grey: np.ndarray
    near_m: float


def observe_opaque_core(current, previous, actor: ForecastObject):
    if not isinstance(actor, ForecastObject):
        raise TypeError('Expected the immutable observed Fast actor geometry')
    rig_ok = (current.rig_id == previous.rig_id and current.snapshot_id != previous.snapshot_id
              and 350_000 <= current.ref_time_us-previous.ref_time_us <= 650_000
              and np.linalg.norm(current.ego_to_world[2, :2])<=.06
              and np.linalg.norm(previous.ego_to_world[2, :2])<=.06
              and _same_lenses(current, previous))
    evidence = (actor.object_id, actor_fingerprint((actor,)), current.content_sha256,
                previous.content_sha256, current.ref_time_us)
    if not rig_ok:
        return BoxReobservation(*evidence, 0, 0, 0, 0, ())
    w, length, height = actor.size_wlh
    if not (.45 <= min(w,length) and max(w,length) <= 12. and .5 <= height <= 4.
            and np.linalg.norm(actor.center_xyz[:2]) <= 12.):
        return BoxReobservation(*evidence, 0, 0, 0, 0, ())

    bounds, core, rotation, centre = _actor_core(actor)
    if core is None:
        return BoxReobservation(*evidence, 0, 0, 0, 0, ())
    view_set = _views_in_current(current, previous)
    targets = _ground_targets(centre, bounds, rotation)
    offsets = np.stack(np.meshgrid(np.linspace(-_PATCH_SPAN_M/2, _PATCH_SPAN_M/2, 7),
                                   np.linspace(-_PATCH_SPAN_M/2, _PATCH_SPAN_M/2, 7),
                                   [0.]),axis=-1).reshape(-1,3)
    eligible = checked = missing = rival = 0
    witnesses = []
    for ref in view_set[:6]:
        origin = ref.origin
        delta = targets-origin
        length_m = np.linalg.norm(delta,axis=1)
        full_enter,full_exit = _intersections(origin,targets,rotation,centre,-bounds,bounds)
        mid_enter,mid_exit = _intersections(origin,targets,rotation,centre,*core)
        # Requiring passage through an inner part prevents credit for a
        # grazing line. Targets must be beyond the outer cuboid, not on it.
        deep = ((mid_exit-mid_enter)*length_m>=.22)
        receivers = ((full_enter>.035)&(full_exit>full_enter)&((1-full_exit)*length_m>=.32)
                     &(mid_exit>mid_enter)&deep&(length_m<=_RANGE_LIMIT_M))
        if not receivers.any():
            continue
        _,valid = _project(ref,targets)
        picks = np.flatnonzero(receivers&valid)
        eligible += len(picks)
        for i in _spaced_targets(picks,targets,rotation,centre,length_m):
            q = targets[i]
            raw_patch = _pixels(ref,q+offsets)
            if raw_patch is None or raw_patch.std()<_MIN_TEXTURE:
                missing += 1
                continue
            d = float(length_m[i])
            lo = max(.035,float(full_enter[i])-.12/d)
            hi = min(.97,float(full_exit[i])+.12/d)
            samples = _probe_target(view_set,ref,q,offsets,raw_patch,lo,hi)
            if samples is None:
                missing += 1
                continue
            checked += 1
            companion, auxiliary, best, alternate, n = samples
            if best<_MIN_MATCH:
                continue
            if best-alternate<_MIN_MARGIN:
                rival += 1
                continue
            height_on_ray = origin[2]+(mid_enter[i]+mid_exit[i])/2.*delta[i,2]
            witnesses.append(FarPlaneMatch(ref.name,companion.name,auxiliary.name,auxiliary.previous,
                                       tuple(map(float,q)),float(height_on_ray),best,alternate,n))
    return BoxReobservation(*evidence,eligible,checked,missing,rival,tuple(witnesses))


def _same_lenses(current, previous):
    return all((a.direction,a.calibration.name,a.calibration.width,a.calibration.height,a.calibration.near_m)
               ==(b.direction,b.calibration.name,b.calibration.width,b.calibration.height,b.calibration.near_m)
               and np.array_equal(a.calibration.intrinsic,b.calibration.intrinsic)
               and np.array_equal(a.calibration.ego_to_camera,b.calibration.ego_to_camera)
               for a,b in zip(current.views,previous.views,strict=True))


def _views_in_current(current, previous):
    import cv2

    cur_into_previous = invert_pose(previous.ego_to_world) @ current.ego_to_world
    views=[]
    for old,bundle,transform in ((False,current,np.eye(4)),(True,previous,cur_into_previous)):
        for view in bundle.views:
            cal = view.calibration
            into_camera = cal.ego_to_camera @ transform
            inv = invert_pose(into_camera)
            views.append(_View(cal.name,old,inv[:3,3],cal.intrinsic@into_camera[:3],
                               cv2.cvtColor(view.rgb,cv2.COLOR_RGB2GRAY),cal.near_m))
    return views


def _actor_core(actor):
    w,length,h=actor.size_wlh
    c,s=cos(actor.yaw),sin(actor.yaw)
    rotation=np.array(((c,-s,0.),(s,c,0.),(0.,0.,1.)))
    centre=np.asarray(actor.center_xyz)
    bounds=np.array((length,w,h))/2
    lo=-.72*bounds
    hi=.72*bounds
    lo[2]=max(lo[2],.22-centre[2])
    if hi[2]<=lo[2]+.12:
        return bounds,None,rotation,centre
    return bounds,(lo,hi),rotation,centre


def _ground_targets(centre,bounds,rotation):
    xy_radius=np.abs(rotation[:2,:2])@bounds[:2]+3.6
    xs=[np.arange(np.ceil((m-r)/_GROUND_STEP_M),np.floor((m+r)/_GROUND_STEP_M)+1)*_GROUND_STEP_M
        for m,r in zip(centre[:2],xy_radius,strict=True)]
    return np.stack(np.meshgrid(*xs,[0.]),axis=-1).reshape(-1,3)


def _intersections(origin,targets,rotation,center,lower,upper):
    o=(origin-center)@rotation
    d=(targets-origin)@rotation
    parallel=np.abs(d)<1e-10
    q=np.where(parallel,1.,d)
    t0,t1=(lower-o)/q,(upper-o)/q
    a=np.where(parallel,-np.inf,np.minimum(t0,t1)).max(axis=1)
    b=np.where(parallel,np.inf,np.maximum(t0,t1)).min(axis=1)
    bad=(parallel&((o<lower)|(o>upper))).any(axis=1)
    a[bad],b[bad]=1.,-1.
    return a,b


def _spaced_targets(picks,targets,rotation,centre,ranges):
    # Cover different parts of the projected shape before nearby repeats.
    seen=set()
    ordered=[]
    for i in sorted(picks,key=lambda j:(ranges[j],j)):
        local=(targets[i]-centre)@rotation
        cell=tuple(np.floor(local[:2]/.65).astype(int))
        if cell in seen:
            continue
        seen.add(cell)
        ordered.append(i)
        if len(ordered)>=_MAX_TARGETS_PER_VIEW:
            break
    return ordered


def _probe_target(views,ref,q,offsets,raw_patch,lo,hi):
    if not lo<hi:
        return None
    ids=[]
    for candidate in views:
        if candidate is ref or np.linalg.norm(candidate.origin-ref.origin)<.45:
            continue
        _,visible=_project(candidate,ref.origin+np.array((lo,hi,1.))[:,None]*(q-ref.origin))
        if visible.all():
            ids.append(candidate)
    # Require two cameras on the *current* raw packet. A past view can add
    # a distinct baseline to that pair but cannot substitute either eye.
    for other in (x for x in ids if not x.previous):
        for aux in ids:
            if other is aux or not _has_independent_baselines(ref,other,aux,q):
                continue
            result=_compare(ref,other,aux,q+offsets,raw_patch,lo,hi)
            if result is not None:
                best,alternate,n=result
                return other,aux,best,alternate,n
    return None


def _has_independent_baselines(ref,other,aux,q):
    ray=q-ref.origin
    ray/=np.linalg.norm(ray)
    a=other.origin-ref.origin
    b=aux.origin-ref.origin
    a,b=a-(a@ray)*ray,b-(b@ray)*ray
    na,nb=np.linalg.norm(a),np.linalg.norm(b)
    return bool(min(na,nb)>=.28 and np.linalg.norm(np.cross(a,b))>=.26*na*nb)


def _compare(ref,other,aux,patch,raw_patch,lo,hi):
    # Each companion's dominant epipolar coordinate advances subpixel steps.
    # Include the four patch corners, not only its centre, in both cameras.
    marks=patch[[0,6,24,42,48]]
    chunks=[np.array((lo,hi))]
    for view in (other,aux):
        for p in marks:
            step=_sweep_grid(view,ref.origin,p,lo,hi)
            if step is None:
                return None
            chunks.append(step)
    ranges=np.unique(np.clip(np.round(np.concatenate(chunks),6),lo,hi))
    if len(ranges)>_MAX_HYPOTHESES:
        return None
    xyz=ref.origin+np.r_[1.,ranges][:,None,None]*(patch-ref.origin)
    scores=[]
    for view in (other,aux):
        sampled=_pixels(view,xyz)
        if sampled is None:
            return None
        scores.append(_ncc(raw_patch,sampled))
    joint=np.minimum(*scores)
    return float(joint[0]),float(joint[1:].max()),len(ranges)


def _sweep_grid(view,origin,p,lo,hi):
    coeff = view.project[:,:3]
    zero=coeff@origin+view.project[:,3]
    rate=coeff@(p-origin)
    xyz=zero+np.array((lo,hi))[:,None]*rate
    if (xyz[:,2]<view.near_m).any():
        return None
    uv=xyz[:,:2]/xyz[:,[2]]
    axis=int(np.argmax(np.abs(uv[1]-uv[0])))
    span=abs(uv[1,axis]-uv[0,axis])
    n=max(1,int(np.ceil(span/_SWEEP_PX_STEP)))
    if n>_MAX_HYPOTHESES:
        return None
    u=np.linspace(uv[0,axis],uv[1,axis],n+1)
    den=u*rate[2]-rate[axis]
    if np.min(np.abs(den))<1e-10:
        return np.array((lo,hi)) if span<=_SWEEP_PX_STEP else None
    return (zero[axis]-u*zero[2])/den


def _project(view,points):
    uvw=points@view.project[:,:3].T+view.project[:,3]
    valid=uvw[:,2]>=view.near_m
    uv=uvw[:,:2]/np.where(valid,uvw[:,2],1.)[:,None]
    h,w=view.grey.shape
    valid&=(uv[:,0]>=1.)&(uv[:,0]<=w-2.)&(uv[:,1]>=1.)&(uv[:,1]<=h-2.)
    return uv,valid


def _pixels(view,xyz):
    import cv2

    shape=xyz.shape[:-1]
    uv,valid=_project(view,xyz.reshape(-1,3))
    if not valid.all():
        return None
    u,v=uv.astype(np.float32).reshape(-1,shape[-1],2).transpose(2,0,1)
    return cv2.remap(view.grey,u.copy(),v.copy(),cv2.INTER_LINEAR).reshape(shape).astype(float)


def _ncc(reference,samples):
    a=reference-reference.mean()
    b=samples-samples.mean(axis=-1,keepdims=True)
    valid=b.std(axis=-1)>=_MIN_TEXTURE
    cross=(b*a).sum(axis=-1)/(np.linalg.norm(a)*np.where(valid,np.linalg.norm(b,axis=-1),1.))
    return np.where(valid,cross,0.)
