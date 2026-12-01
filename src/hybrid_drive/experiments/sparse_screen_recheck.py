"""Sparse current-camera check of a known plane in the straight local stereo rig.

This diagnostic observes the foreground surface, not the contents of its
shadow. Unsupported or competing range evidence cannot release that shadow.
"""

from dataclasses import dataclass

import numpy as np

from hybrid_drive.experiments.stereo_screen import (
    MeasuredScreen, _DISPARITIES, _FOCAL, _H, _W, _X_MAX, _X_MIN, _rectify,
    comparable_screen_shape,
)


_RADIUS = 5
_PATCH = 2 * _RADIUS + 1
_FRACTIONS = np.linspace(.035,.965,7)
_MIN_TEXTURE = 3.
_MIN_NCC = .86
_MIN_ADVANTAGE = .055
_DISJOINT_PX = 2
_SOURCE_RANGE_TOL_M = .60


@dataclass(frozen=True)
class SparseScreenRecheck:
    source_sha256: str
    current_sha256: str
    current_time_us: int
    disposition: str
    screen: MeasuredScreen | None = None
    attempted_patches: int = 0
    reciprocal_patches: int = 0
    competing_patches: int = 0


def recheck_sparse_screen(current,source,world_anchor,*,source_rig_id):
    """Re-measure L0/R0 range at the anchor; never copy old depth into a result.

    The straight fixture keeps world and ego basis aligned (translations only).
    An already bound source anchor is required. Patches scan the represented
    disparity range, including depth rivals outside the old panel's range.
    """
    import cv2

    if not isinstance(source,MeasuredScreen):
        raise TypeError('Expected a previously measured screen')

    def receipt(status,screen=None,*,attempted=0,matched=0,rivals=0):
        return SparseScreenRecheck(source.snapshot_sha256,current.content_sha256,current.ref_time_us,status,
                                   screen,attempted,matched,rivals)

    pose=current.ego_to_world
    if (source_rig_id!=current.rig_id or not 0<current.ref_time_us-source.frame_time_us<6_000_000
            or current.content_sha256==source.snapshot_sha256 or not np.allclose(pose[:3,:3],np.eye(3),atol=1e-8,rtol=0.)):
        return receipt('incompatible_capture')
    anchor=np.asarray(world_anchor,dtype=float)
    if anchor.shape!=(3,) or not np.isfinite(anchor).all():
        raise ValueError('Expected one finite world anchor')
    centre=anchor-pose[:3,3]
    centre_old=np.asarray(source.center_xyz,dtype=float)
    extents=np.asarray((source.y_span,source.z_span),dtype=float)
    slopes=np.asarray(source.slope_yz,dtype=float)
    if (centre_old.shape!=(3,) or extents.shape!=(2,2) or slopes.shape!=(2,)
            or not np.isfinite(centre_old).all() or not np.isfinite(extents).all() or not np.isfinite(slopes).all()
            or not .9<=np.ptp(extents[0])<=6. or not 1.<=np.ptp(extents[1])<=4.
            or (np.abs(slopes)>(.45,.22)).any() or (centre_old[1:]<extents[:,0]).any()
            or (centre_old[1:]>extents[:,1]).any()):
        raise ValueError('Invalid source panel geometry')
    if not _X_MIN<=centre[0]<=_X_MAX or not 1.2<=abs(centre[1])<=6.:
        return receipt('outside_straight_panel_range')
    views={v.calibration.name:v for v in current.views}
    if not {'CAM_L0','CAM_R0'}<=views.keys():
        return receipt('missing_stereo_pair')
    left,right=views['CAM_L0'],views['CAM_R0']
    rig=_rectify(left.calibration,right.calibration)
    if rig is None:
        return receipt('unsupported_stereo_geometry')
    origins=np.asarray(rig.origin)
    local=extents-centre_old[1:,None]
    yz=local[:,0,None]+np.ptp(local,axis=1)[:,None]*_FRACTIONS
    dy,dz=np.meshgrid(*yz,indexing='ij')
    points=centre+np.stack((dy*slopes[0]+dz*slopes[1],dy,dz),axis=-1).reshape(-1,3)
    delta=points-origins
    if (delta[:,0]<.25).any():
        return receipt('outside_straight_panel_range')
    u=np.rint((_W-1)/2-_FOCAL*delta[:,1]/delta[:,0]).astype(int)
    v=np.rint((_H-1)/2-_FOCAL*delta[:,2]/delta[:,0]).astype(int)
    chosen=(u>=_RADIUS)&(u<_W-_RADIUS)&(v>=_RADIUS)&(v<_H-_RADIUS)
    if chosen.sum()<18:
        return receipt('insufficient_projected_panel')
    indices=np.flatnonzero(chosen)
    # Rectify only the search apron for the independently chosen templates.
    x0=max(0,int(u[chosen].min())-_DISPARITIES-_RADIUS)
    x1=min(_W,int(u[chosen].max())+_DISPARITIES+_RADIUS+1)
    y0=int(v[chosen].min())-_RADIUS
    y1=int(v[chosen].max())+_RADIUS+1
    tile=np.s_[y0:y1,x0:x1]
    greys=tuple(cv2.remap(cv2.cvtColor(view.rgb,cv2.COLOR_RGB2GRAY),*(m[tile] for m in maps),cv2.INTER_LINEAR)
                for view,maps in zip((left,right),rig.maps,strict=True))
    valid=tuple(mask[tile] for mask in rig.valid)

    measured=[]
    occupied_pixels=[]
    rivals=matched=0
    for i in indices:
        ui,vi=int(u[i])-x0,int(v[i])-y0
        fm=_matching_peer(*greys,*valid,ui,vi,direction=-1)
        if fm is None:
            continue
        peer,forward_ncc=fm
        bm=_matching_peer(greys[1],greys[0],valid[1],valid[0],peer,vi,direction=1)
        if bm is None or abs(bm[0]-ui)>1:
            continue
        matched+=1
        d=ui-peer
        depth=_FOCAL*rig.baseline/d
        xyz=origins+np.array((depth,((_W-1)/2-u[i])*depth/_FOCAL,((_H-1)/2-v[i])*depth/_FOCAL))
        expected_x=centre[0]+np.dot(slopes,xyz[1:]-centre[1:])
        if abs(xyz[0]-expected_x)>_SOURCE_RANGE_TOL_M:
            rivals+=1
            continue
        if any(abs(u[i]-px)<_PATCH and abs(v[i]-py)<_PATCH for px,py in occupied_pixels):
            continue  # Overlapping reference patches do not add spatial support.
        occupied_pixels.append((u[i],v[i]))
        uncertainty=_FOCAL*rig.baseline/(d-.5)-depth
        measured.append((*xyz,min(forward_ncc,bm[1]),uncertainty))
    counts=dict(attempted=len(indices),matched=matched,rivals=rivals)
    if rivals:
        return receipt('competing_current_range',**counts)
    screen=_fit_patch_plane(current,source,centre,np.asarray(measured))
    if screen is None:
        return receipt('insufficient_current_plane_support',**counts)
    return receipt('confirmed_current_plane',screen,**counts)


def _matching_peer(ref,other,ref_valid,other_valid,u,v,*,direction):
    import cv2

    patch=np.s_[v-_RADIUS:v+_RADIUS+1,u-_RADIUS:u+_RADIUS+1]
    template=ref[patch]
    if template.shape!=(_PATCH,_PATCH) or not ref_valid[patch].all() or template.std()<_MIN_TEXTURE:
        return None
    bounds=sorted((u+direction,u+(_DISPARITIES-1)*direction))
    first=max(_RADIUS,bounds[0])
    last=min(other.shape[1]-_RADIUS-1,bounds[1])
    if first>last:
        return None
    strip=np.s_[patch[0],first-_RADIUS:last+_RADIUS+1]
    window=other[strip]
    # Include every calibrated candidate on both sides of the anchored range;
    # do not count black rectification padding as valid matching pixels.
    spec=cv2.TM_CCOEFF_NORMED
    score=cv2.matchTemplate(window,template,spec).reshape(-1)
    columns=np.convolve(other_valid[strip].all(axis=0).astype(int),np.ones(_PATCH,dtype=int),mode='valid')
    score[columns!=_PATCH]=-1.
    j=int(np.argmax(score)); best=float(score[j])
    if best<_MIN_NCC or window[:,j:j+_PATCH].std()<_MIN_TEXTURE:
        return None
    score[max(0,j-_DISJOINT_PX):j+_DISJOINT_PX+1]=-1.
    if best-float(score.max())<_MIN_ADVANTAGE:
        return None
    return first+j,best


def _fit_patch_plane(current,source,anchor,patches):
    if len(patches)<18:
        return None
    x,y,z,ncc,uncertainty=patches.T
    yc,zc=float(np.median(y)),float(np.median(z))
    yr,zr=(tuple(map(float,np.percentile(values,(5,95)))) for values in (y,z))
    if np.ptp(yr)<.90 or np.ptp(zr)<1. or zr[0]>1.35 or zr[1]<1.70:
        return None
    # Independent support across the fitted range, not a few patches on a
    # stripe or two separated sides that would fill an unmeasured centre.
    bins=(np.linspace(*yr,4),np.linspace(*zr,4))
    if (np.histogram2d(y,z,bins=bins)[0]<1).any():
        return None
    matrix=np.column_stack((np.ones_like(x),y-yc,z-zc))
    coeff,_,rank,_=np.linalg.lstsq(matrix,x,rcond=None)
    xc,sy,sz=map(float,coeff)
    residual=float(np.max(np.abs(x-matrix@coeff)+uncertainty))
    if (rank<3 or residual>.60 or abs(sy)>.45 or abs(sz)>.22
            or (np.abs(np.array((xc,yc,zc))-anchor)>(.60,.55,.48)).any()):
        return None
    face=MeasuredScreen(current.content_sha256,current.ref_time_us,(xc,yc,zc),yr,zr,(sy,sz),residual,
                        float(np.clip(np.median(ncc),0,1)),len(x))
    return face if comparable_screen_shape(source,face) else None
