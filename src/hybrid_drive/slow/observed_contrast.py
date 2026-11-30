"""Bind a visual claim to actual observations and a candidate footprint contrast.

A located comment is an audit artifact. It is not a ``SlowResult`` and it
cannot grant a veto or certify clearance.
"""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import atan2, cos, hypot, remainder, sin, tau

import numpy as np

from hybrid_drive.contracts.planning import CandidateSet
from hybrid_drive.contracts.sensors import CameraSnapshot
from hybrid_drive.fast.forecast_proposals import _EGO_FRONT_M, _EGO_REAR_M, _EGO_WIDTH_M
from hybrid_drive.geometry.camera import CameraCalibration, project_segments
from hybrid_drive.geometry.rigid import invert_pose
from hybrid_drive.slow.protocol import decode_response_object


@dataclass(frozen=True)
class ObservedRegionPair:
    region_id: str
    observation: str
    camera: str
    horizon_s: float
    lead_xyxy: tuple[int, int, int, int]
    alternative_xyxy: tuple[int, int, int, int]


@dataclass(frozen=True)
class ObservedContrast:
    previous_sha256: str
    current_sha256: str
    candidate_set_sha256: str
    lead_id: str
    alternative_id: str
    regions: tuple[ObservedRegionPair, ...]
    content_sha256: str


@dataclass(frozen=True)
class ObservedComment:
    contrast_sha256: str
    preference: str
    region_id: str | None
    explanation: str


def build_observed_contrast(previous: CameraSnapshot, current: CameraSnapshot, plan: CandidateSet,
                            lead_id: str, alternative_id: str) -> ObservedContrast:
    pose = plan.reference_pose
    ego = current.ego_to_world
    if (previous.rig_id!=current.rig_id or not 0<current.ref_time_us-previous.ref_time_us<=1_000_000
            or previous.snapshot_id==current.snapshot_id or plan.snapshot_id!=current.snapshot_id
            or plan.t_ref_s!=current.ref_time_us/1e6 or max(abs(pose.x-ego[0,3]),abs(pose.y-ego[1,3]),
              abs(remainder(pose.heading-atan2(ego[1,0],ego[0,0]),tau)))>1e-9):
        raise ValueError('The comparison must bind consecutive inputs and the actual current ego frame')
    candidates={c.candidate_id:c.trajectory for c in plan.candidates}
    if lead_id==alternative_id or not {lead_id,alternative_id}<=candidates.keys():
        raise ValueError('Choose two different candidates from the same plan')
    lead,alt=candidates[lead_id],candidates[alternative_id]
    regions=[]
    if lead.num_poses>12 or max(v.calibration.width*v.calibration.height for view in (previous,current) for v in view.views)>640*480:
        raise ValueError('Use at most 12 samples and bounded rectified views')
    for source,snapshot in (('current',current),('previous',previous)):
        ref_to_frame=invert_pose(snapshot.ego_to_world) @ ego
        for view in snapshot.views:
            native=view.calibration
            cal=CameraCalibration(native.name,native.width,native.height,native.intrinsic,
                                  native.ego_to_camera @ ref_to_frame,native.near_m)
            for index,(a,b,t) in enumerate(zip(lead.poses,alt.poses,lead.times_s,strict=True)):
                first,second=_region(a,cal),_region(b,cal)
                if first is None or second is None or first==second or not _observed_difference(view.rgb,first,second):
                    continue
                regions.append(ObservedRegionPair(f'{source}:{native.name}:{index}',source,native.name,float(t),first,second))
    # Current evidence is preferred. The geometry-only selection is fixed
    # before a visual model or evaluator answer is received.
    regions=tuple(regions[:32])
    header={'schema':'mv-observed-footprint-contrast-v1','previous':previous.content_sha256,
            'current':current.content_sha256,'plan':plan.candidates_hash,'lead':lead_id,'alternative':alternative_id,
            'regions':[asdict(region) for region in regions]}
    digest=sha256(json.dumps(header,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    return ObservedContrast(previous.content_sha256,current.content_sha256,plan.candidates_hash,lead_id,alternative_id,
                            regions,digest)


def parse_observed_comment(raw: str, contrast: ObservedContrast) -> ObservedComment:
    answer=decode_response_object(raw)
    if answer.keys()!={'contrast_sha256','preference','region_id','explanation'} or answer['contrast_sha256']!=contrast.content_sha256:
        raise ValueError('Comment is not bound to this exact captured trajectory pair')
    preference=answer['preference']
    explanation=answer['explanation']
    region=answer['region_id']
    if preference not in ('lead','alternative','uncertain') or not isinstance(explanation,str) or len(explanation)>256:
        raise ValueError('Expected one bounded descriptive comment')
    if preference=='uncertain':
        if region is not None:
            raise ValueError('An uncertain answer must not present a region as evidence')
    elif not any(r.observation=='current' and r.region_id==region for r in contrast.regions):
        raise ValueError('A preference needs a selectable current observed region, never a projected future or past-only hint')
    return ObservedComment(contrast.content_sha256,preference,region,explanation)


def _region(pose, calibration):
    x,y,yaw=pose
    c,s=cos(yaw),sin(yaw)
    half=_EGO_WIDTH_M/2
    corner=((-_EGO_REAR_M,-half),(_EGO_FRONT_M,-half),(_EGO_FRONT_M,half),(-_EGO_REAR_M,half),(-_EGO_REAR_M,-half))
    points=[(x+c*f-s*l,y+s*f+c*l,0.) for f,l in corner]
    edges=project_segments(points,calibration)
    if sum(hypot(a[0]-b[0],a[1]-b[1]) for a,b in edges)<12.:
        return None
    vertices=np.array([p for edge in edges for p in edge])
    x0,y0=np.floor(vertices.min(axis=0)).astype(int)
    x1,y1=np.ceil(vertices.max(axis=0)).astype(int)+1
    if x1-x0<4 or y1-y0<3:
        return None
    return int(x0),int(y0),min(int(x1),calibration.width),min(int(y1),calibration.height)


def _observed_difference(rgb,first,second):
    mask=np.zeros(rgb.shape[:2],dtype=bool)
    for left,top,right,bottom in (first,second):
        mask[top:bottom,left:right]^=True
    pixels=rgb[mask]
    return len(pixels)>=16 and bool((np.ptp(pixels,axis=0)>=8).any())
