"""Cross-check a fresh geometric hypothesis against independent metric surface samples."""

from dataclasses import asdict, dataclass, field
from hashlib import sha256
from math import cos, sin

import numpy as np

from hybrid_drive.contracts._validation import finite_real, identifier
from hybrid_drive.contracts.sensors import CameraSnapshot
from hybrid_drive.experiments.bounded_io import canonical_json, require_hex
from hybrid_drive.experiments.camera_reobservation import (
    CameraReobservation, Region, _actor_at_previous_frame, _camera, _coarse_signature, _inside,
)
from hybrid_drive.experiments.live_hybrid import _same_capture
from hybrid_drive.fast.forecast_proposals import ForecastObject
from hybrid_drive.geometry.rigid import invert_pose
from hybrid_drive.safety.physical_track_agreement import _visible_height


# Patch spread is not model error. These are cross-model agreement tolerances.
_ABS_SURFACE_TOLERANCE_M = .8
_MIN_AGREEMENT = .55
_MAX_IMAGE_PIXELS = 512_000
_SURFACE_GRID = 18


@dataclass(frozen=True, eq=False, init=False)
class OpticalDepthFrame:
    capture: CameraSnapshot
    camera_name: str
    model_sha256: str
    content_sha256: str
    _optical_z: bytes = field(repr=False)

    def __init__(self, capture: CameraSnapshot, camera_name: str, optical_z, *, model_sha256: str):
        identifier(camera_name, 'depth camera name')
        require_hex(model_sha256,64,'depth model')
        if not isinstance(capture,CameraSnapshot) or (view:=_camera(capture,camera_name)) is None:
            raise ValueError('A depth map requires its exact calibrated RGB source')
        expected = (view.calibration.height,view.calibration.width)
        depth = np.asarray(optical_z)
        if (depth.shape!=expected or depth.size>_MAX_IMAGE_PIXELS or depth.dtype.kind!='f'
                or np.isinf(depth).any() or (depth<=0.).any()):
            raise ValueError('Expected positive optical-axis metres and NaN only for missing returns')
        with np.errstate(over='ignore',invalid='ignore'):
            array = np.asarray(depth,dtype='<f4')
        if np.isinf(array).any() or (array<=0.).any():
            raise ValueError('Metric samples must survive the fixed float32 wire')
        object.__setattr__(self,'capture',capture)
        object.__setattr__(self,'camera_name',camera_name)
        payload=array.tobytes(order='C')
        object.__setattr__(self,'_optical_z',payload)
        object.__setattr__(self,'model_sha256',model_sha256)
        identity=canonical_json({'capture':capture.content_sha256,'camera':camera_name,'model':model_sha256})
        object.__setattr__(self,'content_sha256',sha256(identity+payload).hexdigest())

    @property
    def metres_z(self):
        cal = _camera(self.capture,self.camera_name).calibration
        return np.frombuffer(self._optical_z,dtype='<f4').reshape(cal.height,cal.width)


@dataclass(frozen=True)
class SurfaceAgreement:
    status: str
    supported_fraction: float
    z_p10_p50_p90_m: tuple[float,float,float] | None = None
    local_z_span_m: float | None = None
    projected_fraction: float = 0.
    z_face_p50_m: float | None = None
    signed_residual_p50_m: float | None = None

    @property
    def supported(self):
        return self.status=='surface_agrees'


@dataclass(frozen=True)
class ProposalBatch:
    """Immutable native hypotheses tied to the exact two input captures and model."""
    previous: CameraSnapshot
    current: CameraSnapshot
    model_sha256: str
    boxes: tuple[ForecastObject, ...]
    content_sha256: str = field(init=False)

    def __post_init__(self):
        require_hex(self.model_sha256,64,'proposal model')
        if (not isinstance(self.previous,CameraSnapshot) or not isinstance(self.current,CameraSnapshot)
                or self.previous.rig_id!=self.current.rig_id
                or not 0<self.current.ref_time_us-self.previous.ref_time_us<=600_000):
            raise ValueError('Proposals require their two recent ordered inputs')
        boxes=tuple(self.boxes)
        if (len(boxes)>256 or any(not isinstance(a,ForecastObject) for a in boxes)
                or len({a.object_id for a in boxes})!=len(boxes)):
            raise ValueError('Expected bounded independent proposals with unique identifiers')
        object.__setattr__(self,'boxes',boxes)
        identity=canonical_json({
            'previous':self.previous.content_sha256,'current':self.current.content_sha256,
            'model':self.model_sha256,'boxes':[asdict(a) for a in boxes],
        })
        object.__setattr__(self,'content_sha256',sha256(identity).hexdigest())


@dataclass(frozen=True)
class IndependentMetricPair:
    """A trusted caller joins two model outputs; both models still use the same sensors."""
    previous: OpticalDepthFrame
    current: OpticalDepthFrame
    proposals: ProposalBatch
    proposal_receipt_sha256: str

    def __post_init__(self):
        if (not isinstance(self.previous,OpticalDepthFrame) or not isinstance(self.current,OpticalDepthFrame)
                or self.previous.camera_name!=self.current.camera_name
                or self.previous.model_sha256!=self.current.model_sha256
                or not isinstance(self.proposals,ProposalBatch)
                or self.proposals.content_sha256!=self.proposal_receipt_sha256):
            raise ValueError('Cannot borrow a cuboid from another image or another proposal receipt')
        if self.proposals.model_sha256==self.current.model_sha256:
            raise ValueError('Metric confirmation requires two distinct model artifacts')
        _same_capture(self.previous.capture,self.proposals.previous)
        _same_capture(self.current.capture,self.proposals.current)


@dataclass(frozen=True)
class MetricFrameLease:
    """Trusted scheduler times; no late evidence can move itself to a new frame."""
    pair: IndependentMetricPair
    capture_monotonic_s: float
    received_monotonic_s: float
    frame_deadline_monotonic_s: float
    previous_canonical_sha256: str
    current_canonical_sha256: str

    def __post_init__(self):
        if not isinstance(self.pair,IndependentMetricPair):
            raise ValueError('A lease requires independent metric evidence')
        require_hex(self.previous_canonical_sha256,64,'canonical previous view')
        require_hex(self.current_canonical_sha256,64,'canonical current view')
        captured,received,deadline=(finite_real(x,'metric scheduler time') for x in
                                      (self.capture_monotonic_s,self.received_monotonic_s,
                                       self.frame_deadline_monotonic_s))
        if not 0.<=captured<=received or deadline<=captured:
            raise ValueError('Expected ordered capture and receipt, and a positive frame lease')

    def check(self,now,lead,minimum_lead):
        if not self.received_monotonic_s<=now:
            return 'metric_result_pending'
        if now>=self.valid_until(lead,minimum_lead):
            return 'metric_result_expired'
        return None

    def valid_until(self,lead,minimum_lead):
        return min(self.frame_deadline_monotonic_s,self.capture_monotonic_s+lead-minimum_lead)


@dataclass(frozen=True)
class DepthAssociation:
    status: str
    actor: ForecastObject | None = None
    previous: SurfaceAgreement | None = None
    current: SurfaceAgreement | None = None
    checked_boxes: int = 0


def associate_metric_pair(
    pair: IndependentMetricPair, trace: CameraReobservation, history: tuple[CameraSnapshot, ...],
    camera_name: str,
) -> DepthAssociation:
    """Same tracked pixels, two actual depth exposures, one measured fresh cuboid."""
    if (len(history)<3 or trace.current_roi_xyxy is None or trace.previous_roi_xyxy is None
            or camera_name!=pair.current.camera_name):
        return DepthAssociation('no_bound_camera_track')
    previous,current=history[-2:]
    try:
        _same_capture(previous,pair.previous.capture)
        _same_capture(current,pair.current.capture)
    except ValueError:
        return DepthAssociation('depth_frame_mismatch')
    if not (_local_same_view(previous,pair.previous.capture,camera_name,trace.previous_roi_xyxy)
            and _local_same_view(current,pair.current.capture,camera_name,trace.current_roi_xyxy)
            and _local_same_view(previous,pair.proposals.previous,camera_name,trace.previous_roi_xyxy)
            and _local_same_view(current,pair.proposals.current,camera_name,trace.current_roi_xyxy)):
        return DepthAssociation('depth_pixels_mismatch')

    candidates=[]
    competing=0
    best=None
    for actor in pair.proposals.boxes:
        if not _visible_height(actor):
            continue
        seen_now=surface_support(pair.current,trace.current_roi_xyxy,actor)
        if best is None or (seen_now.supported_fraction,seen_now.projected_fraction)>(
                best.supported_fraction,best.projected_fraction):
            best=seen_now
        if not seen_now.supported:
            continue
        competing+=1
        backprojected=_actor_at_previous_frame(actor,current,previous,actor.velocity_xy)
        if backprojected is None:
            continue
        seen_before=surface_support(pair.previous,trace.previous_roi_xyxy,backprojected)
        if seen_before.supported:
            candidates.append((actor,seen_before,seen_now))
    if competing>1:
        return DepthAssociation('ambiguous_depth_proposals',checked_boxes=len(pair.proposals.boxes))
    if not candidates:
        return DepthAssociation('no_two_frame_metric_support',current=best,checked_boxes=len(pair.proposals.boxes))
    ((actor,about_previous,about_current),)=candidates
    return DepthAssociation('two_frame_metric_support',actor,about_previous,about_current,len(pair.proposals.boxes))


def _local_same_view(low,high,camera_name,roi):
    first,second=(_camera(s,camera_name) for s in (low,high))
    if first is None or second is None or first.calibration.near_m!=second.calibration.near_m:
        return False
    if first.rgb.shape==second.rgb.shape:
        return first.pixels_sha256==second.pixels_sha256
    a,b=(_coarse_signature(v.rgb,roi) for v in (first,second))
    return a is not None and b is not None and float(a@b)>=.75


def surface_support(depth: OpticalDepthFrame, roi: Region, actor: ForecastObject) -> SurfaceAgreement:
    """Test optical Z against the visible face of an oriented cuboid, not its center."""
    if not _inside(roi):
        return SurfaceAgreement('actor_region_not_visible',0.)
    view=_camera(depth.capture,depth.camera_name)
    cal=view.calibration
    pixels=_patch_pixels(roi,cal.width,cal.height)
    if len(pixels)<24:
        return SurfaceAgreement('insufficient_depth_area',0.)
    mx,my=pixels.T
    z=depth.metres_z[my,mx].astype(float)
    finite=np.isfinite(z)&(z>=.6)&(z<=60.)
    if finite.mean()<.70:
        return SurfaceAgreement('missing_depth_samples',0.)
    rays=np.column_stack((mx,my,np.ones(len(pixels))))@np.linalg.inv(cal.intrinsic).T
    camera_to_ego=invert_pose(cal.ego_to_camera)
    directions=rays@camera_to_ego[:3,:3].T
    origin=camera_to_ego[:3,3]
    face=_visible_faces(actor,origin,directions,near_m=cal.near_m)
    reaches=finite&np.isfinite(face)
    valid=reaches&(np.abs(z-face)<=_ABS_SURFACE_TOLERANCE_M)
    ratio=float(valid.mean())
    quantiles=tuple(map(float,np.quantile(z[finite],(.10,.50,.90))))
    diagnostics={'projected_fraction':float(reaches.mean())}
    if reaches.any():
        diagnostics.update(z_face_p50_m=float(np.median(face[reaches])),
                           signed_residual_p50_m=float(np.median(z[reaches]-face[reaches])))
    if ratio<_MIN_AGREEMENT:
        return SurfaceAgreement('face_disagrees',ratio,quantiles,**diagnostics)
    heights=origin[2]+z[valid]*directions[valid,2]
    vertical_span=float(np.quantile(heights,.90)-np.quantile(heights,.10))
    if vertical_span<min(.30,.25*actor.size_wlh[2]):
        return SurfaceAgreement('flat_surface_only',ratio,quantiles,vertical_span,**diagnostics)
    return SurfaceAgreement('surface_agrees',ratio,quantiles,vertical_span,**diagnostics)


def _patch_pixels(roi,width,height):
    x0,y0,x1,y1=np.asarray(roi)*[width,height,width,height]-.5
    dx,dy=.20*(x1-x0),.20*(y1-y0)
    x=np.unique(np.linspace(x0+dx,x1-dx,_SURFACE_GRID).round().astype(int))
    y=np.unique(np.linspace(y0+dy,y1-dy,_SURFACE_GRID).round().astype(int))
    return np.column_stack((np.tile(x,len(y)),np.repeat(y,len(x))))


def _visible_faces(actor,origin,directions,*,near_m):
    c,s=cos(actor.yaw),sin(actor.yaw)
    rotation=np.asarray(((c,-s,0.),(s,c,0.),(0.,0.,1.)))
    p=(origin-actor.center_xyz)@rotation
    d=directions@rotation
    width,length,height=actor.size_wlh
    half=.5*np.array([length,width,height])
    parallel=np.abs(d)<1e-8
    safe=np.where(parallel,1.,d)
    t0,t1=(-half-p)/safe,(half-p)/safe
    enter=np.max(np.where(parallel,-np.inf,np.minimum(t0,t1)),axis=1)
    exit_=np.min(np.where(parallel,np.inf,np.maximum(t0,t1)),axis=1)
    hit=(~(parallel&(np.abs(p)>half)).any(axis=1))&(enter>=near_m)&(enter<=exit_)
    return np.where(hit,enter,np.nan)
