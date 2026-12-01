"""Rectified stereo measurements of finite visible screens; no body completion."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from hybrid_drive.experiments.occlusion_geometry import _camera_origin, _project
from hybrid_drive.fast.forecast_proposals import _EGO_FRONT_M, ForecastObject


_W, _H, _FOCAL = 1280, 720, 640.
_DISPARITIES = 256
_X_MIN, _X_MAX = 6., 42.
_MIN_POINTS = 160


@dataclass(frozen=True)
class MeasuredScreen:
    snapshot_sha256: str
    frame_time_us: int
    center_xyz: tuple[float, float, float]
    y_span: tuple[float, float]
    z_span: tuple[float, float]
    slope_yz: tuple[float, float]
    residual_m: float
    ncc: float
    points: int

    def as_bridge_prior(self, index):
        # Only the observed rectangle. Thickness gives it a finite projection
        # for the existing Bridge; it is not an observed body dimension.
        x, _, _ = self.center_xyz
        y, z = (sum(self.y_span) / 2, sum(self.z_span) / 2)
        return ForecastObject(f'stereo-screen-{index}', (x, y, z),
                              (self.y_span[1]-self.y_span[0], .05, self.z_span[1]-self.z_span[0]),
                              0., (0.,0.), self.ncc)

    def center_in_world(self, snapshot):
        if (self.snapshot_sha256,self.frame_time_us)!=(snapshot.content_sha256,snapshot.ref_time_us):
            raise ValueError('Measured screen belongs to another capture')
        xyz=snapshot.ego_to_world[:3,:3] @ self.center_xyz + snapshot.ego_to_world[:3,3]
        return tuple(map(float,xyz))


@dataclass(frozen=True)
class _Rig:
    maps: tuple
    valid: tuple
    u: np.ndarray
    v: np.ndarray
    origin: np.ndarray
    baseline: float


def observe_screens(snapshot,*,world_anchor=None):
    import cv2

    if np.linalg.norm(snapshot.ego_to_world[2,:2]) > .06:
        return ()
    views={v.calibration.name:v for v in snapshot.views}
    if not {'CAM_L0','CAM_R0'}<=views.keys():
        return ()
    pair=(views['CAM_L0'],views['CAM_R0'])
    rig=_rectify(*(v.calibration for v in pair))
    if rig is None:
        return ()
    area=(_H,_W,0,0) if world_anchor is None else _projected_area(snapshot,rig,world_anchor)
    if area is None:
        return ()
    y1,x1,y0,x0=area
    tile=np.s_[y0:y1,x0:x1]
    left,right=(cv2.remap(cv2.cvtColor(view.rgb,cv2.COLOR_RGB2GRAY),*(m[tile] for m in maps),cv2.INTER_LINEAR)
                for view,maps in zip(pair,rig.maps,strict=True))
    dl=_matcher(0).compute(left,right).astype(np.float32)/16.
    dr=_matcher(-_DISPARITIES).compute(right,left).astype(np.float32)/16.
    u,v=rig.u[tile],rig.v[tile]
    ur,vr=u-x0-dl,v-y0
    inverse=cv2.remap(dr,ur,vr,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=-257.)
    support=cv2.remap(rig.valid[1][tile],ur,vr,cv2.INTER_NEAREST)>0
    reciprocal=(dl>0)&(np.abs(dl+inverse)<=1.)&(rig.valid[0][tile]>0)&support
    depth=_FOCAL*rig.baseline/np.where(dl>0,dl,1.)
    x=rig.origin[0]+depth
    y=rig.origin[1]-(u-(_W-1)/2)*depth/_FOCAL
    z=rig.origin[2]-(v-(_H-1)/2)*depth/_FOCAL
    inside=(x>=_X_MIN)&(x<=_X_MAX)&(np.abs(y)>=1.2)&(np.abs(y)<=6.)&(z>=.35)&(z<=3.7)
    textured,ncc=_patch_agreement(left,cv2.remap(right,ur,vr,cv2.INTER_LINEAR))
    return _fit_screens(snapshot,x,y,z,ncc,reciprocal&inside&textured)


def _projected_area(snapshot,rig,world_anchor):
    pose=snapshot.ego_to_world
    xyz=pose[:3,:3].T@(np.asarray(world_anchor)-pose[:3,3])
    if not _X_MIN<=xyz[0]<=_X_MAX:
        return None
    d=(max(1.,xyz[0]-1.2-rig.origin[0]), xyz[0]+1.2-rig.origin[0])
    east=[(_W-1)/2-_FOCAL*(y-c)/t for t in d for y in (xyz[1]-2.2,xyz[1]+2.2)
          for c in (rig.origin[1],rig.origin[1]-rig.baseline)]
    down=[(_H-1)/2-_FOCAL*(z-rig.origin[2])/t for t in d for z in (.25,3.8)]
    # Both matching directions need a disparity-sized lead-in. Coordinates
    # are afterwards rebased only for remap, not for triangulation.
    x0=max(0,int(np.floor(min(east)))-_DISPARITIES-8)
    x1=min(_W,int(np.ceil(max(east)))+_DISPARITIES+8)
    y0=max(0,int(np.floor(min(down)))-8)
    y1=min(_H,int(np.ceil(max(down)))+8)
    if x1-x0<=_DISPARITIES+8 or y1-y0<20:
        return None
    return y1,x1,y0,x0


@lru_cache(maxsize=4)
def _rectify(left,right,*,focal=_FOCAL):
    import cv2

    cams=left,right
    origins=tuple(-c.ego_to_camera[:3,:3].T@c.ego_to_camera[:3,3] for c in cams)
    separation=origins[0]-origins[1]
    if np.linalg.norm(separation[[0,2]])>1e-8 or separation[1]<.5:
        return None
    u,v=np.meshgrid(np.arange(_W,dtype=np.float32),np.arange(_H,dtype=np.float32))
    rays=np.stack((np.ones_like(u),-(u-(_W-1)/2)/focal,-(v-(_H-1)/2)/focal),axis=-1)
    maps,mask=[],[]
    for c in cams:
        q=(rays @ c.ego_to_camera[:3,:3].T) @ c.intrinsic.T
        with np.errstate(divide='ignore',invalid='ignore'):
            uv=q[...,:2]/q[...,[2]]
        valid=((q[...,2]>1e-6)&(uv[...,0]>=1)&(uv[...,0]<c.width-2)&
               (uv[...,1]>=1)&(uv[...,1]<c.height-2))
        maps.append(cv2.convertMaps(np.where(valid[...,None],uv,-1.).astype(np.float32),None,cv2.CV_16SC2))
        mask.append(valid.astype(np.uint8))
    return _Rig(tuple(maps),tuple(mask),u,v,origins[0],float(separation[1]))


def _matcher(origin):
    import cv2

    return cv2.StereoSGBM_create(minDisparity=origin,numDisparities=_DISPARITIES,blockSize=5,
            P1=200,P2=800,disp12MaxDiff=1,preFilterCap=31,uniquenessRatio=10,speckleWindowSize=50,
            speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def _patch_agreement(a,b):
    import cv2

    a,b=a.astype(np.float32),b.astype(np.float32)
    def mean(value):
        return cv2.boxFilter(value,-1,(7,7),normalize=True)
    am,bm=mean(a),mean(b)
    av,bv=(mean(a*a)-am**2).clip(0),(mean(b*b)-bm**2).clip(0)
    ncc=(mean(a*b)-am*bm)/np.sqrt((av*bv).clip(.01))
    return ((ncc>=.70)&(av>=9.)&(bv>=9.)), ncc


def _fit_screens(snapshot,x,y,z,ncc,selected):
    import cv2

    result=[]
    edges=np.arange(_X_MIN,_X_MAX+.001,.5)
    kernel=np.ones((5,5),np.uint8)
    for sign in (-1,1):
        side=selected&(y*sign>0.)
        hist,_=np.histogram(x[side],edges)
        support=np.convolve(hist,[1,1,1],mode='same')
        peaks=sorted(np.flatnonzero(hist),key=lambda p:(-support[p],p))
        visited=[]
        for peak in peaks:
            if len(visited)>=12 or support[peak]<_MIN_POINTS:
                break
            if any(abs(peak-p)<=1 for p in visited):
                continue
            visited.append(peak)
            near=side&(np.abs(x-(edges[peak]+.25))<=.65)
            connected=cv2.morphologyEx(near.astype(np.uint8),cv2.MORPH_CLOSE,kernel)
            _,labels,stats,_=cv2.connectedComponentsWithStats(connected,connectivity=8)
            for k,stats_row in enumerate(stats[1:],1):
                if stats_row[cv2.CC_STAT_AREA]<_MIN_POINTS:
                    continue
                good=near&(labels==k)
                if good.sum()<_MIN_POINTS:
                    continue
                found=_fit_component(snapshot,x[good],y[good],z[good],ncc[good])
                if found is not None:
                    result.append((found,np.flatnonzero(good)))
    distinct=[]
    for found,pixels in sorted(result,key=lambda r:-r[0].points):
        # Adjacent histograms rediscover the same component. Do not suppress
        # nearby but independently supported surfaces into a false unique match.
        if not any(len(np.intersect1d(pixels,earlier,assume_unique=True)) >= .65*min(len(pixels),len(earlier))
                   for _,earlier in distinct):
            distinct.append((found,pixels))
    return tuple(found for found,_ in distinct)


def _fit_component(snapshot,x,y,z,ncc):
    yy,zz=np.median(y),np.median(z)
    y_span,z_span=np.percentile(y,(5,95)),np.percentile(z,(5,95))
    if np.ptp(y_span)<.90 or np.ptp(z_span)<1. or z_span[0]>1.35 or z_span[1]<1.70:
        return None
    matrix=np.column_stack((np.ones_like(y),y-yy,z-zz))
    coeff=np.linalg.lstsq(matrix,x,rcond=None)[0]
    x0,dy,dz=coeff
    residual=float(np.percentile(np.abs(x-matrix@coeff),90))
    if abs(dy)>.45 or abs(dz)>.22 or residual>.4:
        return None
    # A range rectangle must not bridge a large unmeasured hole.
    coverage=np.histogram2d(y,z,bins=(np.linspace(*y_span,4),np.linspace(*z_span,4)))[0]
    if (coverage<8).any():
        return None
    return MeasuredScreen(snapshot.content_sha256,snapshot.ref_time_us,(float(x0),float(yy),float(zz)),
                          tuple(map(float,y_span)),tuple(map(float,z_span)),(float(dy),float(dz)),
                          residual,float(np.clip(np.median(ncc),0,1)),len(x))


def comparable_screen_shape(a,b):
    qa=(a.y_span[1]-a.y_span[0],a.z_span[1]-a.z_span[0])
    qb=(b.y_span[1]-b.y_span[0],b.z_span[1]-b.z_span[0])
    return (all(.65<=x/y<=1.55 for x,y in zip(qa,qb,strict=True))
            and np.max(np.abs(np.subtract(a.slope_yz,b.slope_yz)))<=.22)


def shadow_line_from_surface(snapshot, face):
    """Where a hidden roadside approach becomes plausible for this finite screen."""
    if (face.snapshot_sha256,face.frame_time_us)!=(snapshot.content_sha256,snapshot.ref_time_us):
        raise ValueError('A screen cannot establish visibility on another capture')
    x0,y0,z0=face.center_xyz
    ymin,ymax=face.y_span
    zmin,zmax=face.z_span
    ay,az=face.slope_yz
    normal=np.array((1.,-ay,-az))
    centre=np.asarray(face.center_xyz)
    cameras=tuple((view,_camera_origin(view)) for view in snapshot.views)
    scale=max(.2,face.residual_m)
    valid=[]
    for dx in (.6,1.2,2.4,3.6):
        for y in (y0-.1*(ymax-ymin),y0+.1*(ymax-ymin)):
            x=x0+ay*(y-y0)+dx
            targets=np.array(((x,y,.67),(x,y,1.35)))
            aimed=np.zeros(2,dtype=bool)
            blocked=True
            for view,origin in cameras:
                _,yes=_project(view,targets,border=1.)
                aimed|=yes
                for target in targets[yes]:
                    ray=target-origin
                    component=ray@normal
                    if component<=0.:
                        blocked=False
                        break
                    for shift in (-scale,scale):
                        t=((centre-origin)@normal+shift)/component
                        _,p,q=origin+t*ray
                        blocked &= (0.<t<1. and ymin+.06<=p<=ymax-.06 and zmin+.06<=q<=zmax-.06)
                if not blocked:
                    break
            if blocked and aimed.all():
                valid.append(x)
    if len(valid)<2:
        return None
    # Reserve the near side of the screen, not an imaginary far bumper.
    return float(min(min(valid),x0)-_EGO_FRONT_M-.35-scale)
