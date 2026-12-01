"""One bounded straight restart in the research simulator, not a road-clearance claim."""

from dataclasses import dataclass
from math import cos, sin

import numpy as np
from PIL import Image

from hybrid_drive.fast.forecast_proposals import _EGO_FRONT_M, _EGO_REAR_M, _EGO_WIDTH_M
from hybrid_drive.safety.kinematics import check_kinematics


_STOP_SPEED_MPS=.06
_STOP_ACCEL_MPS2=.15
_MAX_ADVANCE_M=1.
_MAX_FIRST_STEP_M=.05
_GROUND_MARGIN_M=.12
_ACTOR_MARGIN_M=.20
_TILE_M=.14
_PATCH=np.linspace(-.075,.075,7)
_Z_ALTERNATIVES=(.20,.42)
_MIN_CORRELATION=.88
_MIN_UNIQUENESS=.09
_MIN_TEXTURE_STD=2.


@dataclass(frozen=True)
class ResumeNomination:
    snapshot_sha256: str
    rgb_sha256: str
    plan_sha256: str
    candidate_id: str
    tiles: int


@dataclass(frozen=True)
class ResumeProbe:
    status: str
    nomination: ResumeNomination | None = None
    tiles: int = 0


def stopped_pair(ready):
    p,c=ready.previous,ready.current
    if not .35<=(c.ref_time_us-p.ref_time_us)/1e6<=.65:
        return False
    if any(v is None or v.vx_mps<0. or max(abs(v.vx_mps),abs(v.vy_mps))>_STOP_SPEED_MPS
           or max(abs(v.ax_mps2),abs(v.ay_mps2))>_STOP_ACCEL_MPS2 for v in (p.motion,c.motion)):
        return False
    return (np.linalg.norm(c.ego_to_world[:3,3]-p.ego_to_world[:3,3])<=.04
            and np.linalg.norm(c.ego_to_world[:3,:3]-p.ego_to_world[:3,:3])<=.035)


def same_wire_rgb(low,high):
    # The simulator's high/low representations must be from the same raw
    # packet, not merely two calibrations with similar focal lengths.
    for a,b in zip(low.views,high.views,strict=True):
        expected=np.asarray(Image.fromarray(b.rgb).resize((a.calibration.width,a.calibration.height),
                                                          Image.Resampling.LANCZOS))
        if not np.array_equal(a.rgb,expected):
            return False
    return True


def probe_resume(ready, current_high, limits):
    if not stopped_pair(ready):
        return ResumeProbe('not_a_confirmed_stop')
    # A single original candidate, no alteration of or approval by its name.
    chosen=next((x for x in ready.plan.candidates if x.candidate_id=='ease_forward'),None)
    if chosen is None:
        return ResumeProbe('creep_unavailable')
    poses=chosen.trajectory.poses
    along=poses[:,0]
    if (chosen.trajectory.interval_s!=.5 or np.max(np.abs(poses[:,1:]))>1e-8
            or not 0.<along[0]<=_MAX_FIRST_STEP_M or not .1<=along[-1]<=_MAX_ADVANCE_M
            or (np.diff(along)<0.).any() or not check_kinematics(chosen.trajectory,ready.motion,limits).within_limits):
        return ResumeProbe('creep_outside_envelope')
    if not predicted_strip_clear(chosen,ready.forecast.scene.boxes):
        return ResumeProbe('fast_forecast_conflicts')
    # Positive multi-camera surface agreement in the strip not occupied by the
    # vehicle yet. The initial footprint under the car is not an input.
    points=_strip_centres(float(along[-1])+_GROUND_MARGIN_M)
    road=ready.forecast.current_road
    threshold=ready.forecast.onroad_probability
    if road is None or threshold is None:
        return ResumeProbe('no_current_road_evidence',tiles=len(points))
    for x,y in points:
        cell=road.grid.index(x,y)
        if cell is None or not road.known[cell] or road.drivable[cell]<threshold:
            return ResumeProbe('unobserved_or_unsupported_road',tiles=len(points))
    if not stereo_ground_agreement(current_high,points):
        return ResumeProbe('stereo_did_not_confirm_surface',tiles=len(points))
    return ResumeProbe(
        'stereo_supported_await_independent',
        ResumeNomination(ready.current.content_sha256,current_high.content_sha256,ready.plan.candidates_hash,
                         chosen.candidate_id,len(points)),
        len(points),
    )


def predicted_strip_clear(candidate,boxes):
    """Conservative continuous XY enclosure of the sampled straight hypotheses.

    Actuation is bounded to the first step, but we check all sampled intervals
    and a fixed buffer. Linear observed velocities are hypotheses, not truth.
    """
    t=np.r_[0.,candidate.trajectory.times_s]
    x=np.r_[0.,candidate.trajectory.poses[:,0]]
    ego_min=x[:-1]-_EGO_REAR_M-_ACTOR_MARGIN_M
    ego_max=x[1:]+_EGO_FRONT_M+_ACTOR_MARGIN_M+_GROUND_MARGIN_M
    for actor in boxes:
        width,length,_=actor.size_wlh
        c,s=abs(cos(actor.yaw)),abs(sin(actor.yaw))
        half_x=.5*(length*c+width*s)
        half_y=.5*(length*s+width*c)
        xx=actor.center_xyz[0]+t*actor.velocity_xy[0]
        yy=actor.center_xyz[1]+t*actor.velocity_xy[1]
        left,right=np.minimum(xx[:-1],xx[1:])-half_x,np.maximum(xx[:-1],xx[1:])+half_x
        lower,upper=np.minimum(yy[:-1],yy[1:])-half_y,np.maximum(yy[:-1],yy[1:])+half_y
        lateral=(upper>=-_EGO_WIDTH_M/2-_ACTOR_MARGIN_M)&(lower<=_EGO_WIDTH_M/2+_ACTOR_MARGIN_M)
        if ((left<=ego_max)&(right>=ego_min)&lateral).any():
            return False
    return True


def _strip_centres(length):
    n=int(np.ceil(length/_TILE_M))
    m=int(np.ceil(_EGO_WIDTH_M/_TILE_M))
    x=_EGO_FRONT_M+np.linspace(.075,length-.075,n+1)
    y=np.linspace(-_EGO_WIDTH_M/2,_EGO_WIDTH_M/2,m+1)
    return np.column_stack((np.repeat(x,len(y)),np.tile(y,len(x))))


def stereo_ground_agreement(snapshot,points):
    views={v.calibration.name:v for v in snapshot.views}
    if not {'CAM_L0','CAM_R0'}<=views.keys():
        return False
    left,right=views['CAM_L0'],views['CAM_R0']
    centres=[]
    for view in (left,right):
        transform=view.calibration.ego_to_camera
        centres.append(-transform[:3,:3].T@transform[:3,3])
    if np.linalg.norm(centres[0]-centres[1])<.5:
        return False
    offsets=np.stack(np.meshgrid(_PATCH,_PATCH),axis=-1).reshape(-1,2)
    xy=(points[:,None,:]+offsets).reshape(-1,2)
    score,valid=_similarity(left,right,xy,len(points),z=0.)
    if not (valid&(score>=_MIN_CORRELATION)).all():
        return False
    for z in _Z_ALTERNATIVES:
        competitor,representable=_similarity(left,right,xy,len(points),z=z)
        if not (representable&(score-competitor>=_MIN_UNIQUENESS)).all():
            return False
    return True


def _similarity(left,right,xy,num_tiles,z):
    xyz=np.column_stack((xy,np.full(len(xy),z)))
    first,left_ok=_samples(left,xyz,num_tiles)
    second,right_ok=_samples(right,xyz,num_tiles)
    one=first-first.mean(axis=1,keepdims=True)
    two=second-second.mean(axis=1,keepdims=True)
    scale=np.linalg.norm(one,axis=1)*np.linalg.norm(two,axis=1)
    texture=(one.std(axis=1)>=_MIN_TEXTURE_STD)&(two.std(axis=1)>=_MIN_TEXTURE_STD)
    with np.errstate(divide='ignore',invalid='ignore'):
        score=np.where(texture,np.sum(one*two,axis=1)/scale,0.)
    if z==0.:
        left_ok=left_ok&texture
    return score,left_ok&right_ok


def _samples(view,xyz,num_tiles):
    import cv2

    cal=view.calibration
    cam=xyz@cal.ego_to_camera[:3,:3].T+cal.ego_to_camera[:3,3]
    q=cam@cal.intrinsic.T
    valid=cam[:,2]>=cal.near_m
    denom=np.where(valid,q[:,2],1.)
    u,v=q[:,0]/denom,q[:,1]/denom
    valid&=(u>=1.)&(u<=cal.width-2.)&(v>=1.)&(v<=cal.height-2.)
    shape=(num_tiles,len(_PATCH)**2)
    grey=cv2.cvtColor(view.rgb,cv2.COLOR_RGB2GRAY)
    pixels=cv2.remap(grey,np.where(valid,u,0.).astype(np.float32).reshape(shape),
                     np.where(valid,v,0.).astype(np.float32).reshape(shape),cv2.INTER_LINEAR)
    return pixels.astype(float),valid.reshape(shape).all(axis=1)
