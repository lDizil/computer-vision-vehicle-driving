"""Corroborate an absolute path rejection by matching a measured actor.

Two model-local IDs do not identify the same object. Match them on a common
current camera observation and metric geometry, then check the *same* actor
pair at each candidate sample. A match is a hypothesis, not a sensor truth.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from hashlib import sha256
from math import ceil, floor, hypot

import numpy as np

from hybrid_drive.contracts.sensors import CameraSnapshot
from hybrid_drive.fast.forecast_proposals import ForecastObject
from hybrid_drive.safety.timed_contact import TimedContacts, actor_fingerprint


_MIN_ROI_IOU = .4
_MAX_Z_DIFFERENCE_M = .6
_MAX_VELOCITY_DIFFERENCE_MPS = 1.
_CONTACT_MARGIN_M = .05
_EGO_PROXY_HEIGHT_M = 1.7
_MIN_VERTICAL_OVERLAP_M = .15


@dataclass(frozen=True)
class TrackMatch:
    shared_actor_id: str
    independent_actor_id: str
    camera: str
    roi_iou: float
    current_distance_m: float
    future_distances_m: tuple[float, ...]
    distance_limit_m: float
    roi_rgb_sha256: str | None = None


@dataclass(frozen=True)
class BlockedPathsWitness:
    shared_actor_id: str
    independent_actor_id: str
    camera: str
    t_s: float
    shared_largest_gap_m: float
    independent_largest_gap_m: float
    center_difference_m: float
    roi_rgb_sha256: str


@dataclass(frozen=True)
class TrackAgreement:
    shared: TimedContacts
    independent: TimedContacts
    snapshot_sha256: str
    matches: tuple[TrackMatch, ...]

    def corroborated_blocks(self, eligible: tuple[str, ...]) -> tuple[BlockedPathsWitness, ...]:
        if not eligible or not self.matches:
            return ()
        rows = [self.shared.candidate_ids.index(name) for name in eligible]
        left, right = self.shared.gaps[rows], self.independent.gaps[rows]
        found = []
        for match in self.matches:
            if match.roi_rgb_sha256 is None:
                continue
            si = self.shared.actor_ids.index(match.shared_actor_id)
            ii = self.independent.actor_ids.index(match.independent_actor_id)
            for n, stamp in enumerate(self.shared.times_s[1:], 1):
                # The closest candidate to escaping is the one with the largest gap.
                a, b = float(left[:,si,n].max()), float(right[:,ii,n].max())
                distance = match.future_distances_m[n-1]
                if max(a,b)<=-_CONTACT_MARGIN_M and distance<=match.distance_limit_m:
                    found.append(BlockedPathsWitness(match.shared_actor_id,match.independent_actor_id,match.camera,
                                                      stamp,a,b,distance,match.roi_rgb_sha256))
        return tuple(sorted(found,key=lambda r:(r.t_s,r.shared_actor_id,r.independent_actor_id)))


def match_observed_tracks(
    shared: TimedContacts, independent: TimedContacts,
    shared_actors: Sequence[ForecastObject], independent_actors: Sequence[ForecastObject],
    shared_rois: Mapping[str, tuple[str, tuple[float,float,float,float]]],
    independent_rois: Mapping[str, tuple[str, tuple[float,float,float,float]]],
    *, snapshot: CameraSnapshot,
) -> TrackAgreement:
    """Use only positive, unambiguous links between actual image-backed priors."""
    if (shared.plan_sha256,shared.snapshot_id,shared.ref_time_s,shared.candidate_ids,shared.times_s) != (
            independent.plan_sha256,independent.snapshot_id,independent.ref_time_s,independent.candidate_ids,independent.times_s
    ) or (snapshot.snapshot_id,snapshot.ref_time_us/1e6)!=(shared.snapshot_id,shared.ref_time_s):
        raise ValueError('Track association requires the same capture, time grid and candidate set')
    a = _indexed(shared,shared_actors,shared_rois)
    b = _indexed(independent,independent_actors,independent_rois)
    possible: list[TrackMatch] = []
    for shared_id,(camera,roi) in shared_rois.items():
        for independent_id,(other_camera,other_roi) in independent_rois.items():
            if camera!=other_camera:
                continue
            edge = _match(a[shared_id],b[independent_id],camera,roi,other_roi,shared.times_s)
            if edge is not None:
                possible.append(edge)
    left = {key:0 for key in shared_rois}
    right = {key:0 for key in independent_rois}
    for edge in possible:
        left[edge.shared_actor_id]+=1
        right[edge.independent_actor_id]+=1
    cameras = {view.calibration.name:view.rgb for view in snapshot.views}
    pairs = []
    for edge in possible:
        i,j = edge.shared_actor_id,edge.independent_actor_id
        if left[i]!=1 or right[j]!=1:
            continue
        if (any(k!=j and _metric_relationship(a[i],other) is not None for k,other in b.items())
                or any(k!=i and _metric_relationship(other,b[j]) is not None for k,other in a.items())):
            continue
        # Qualify after disambiguation: discarding one competitor does not
        # turn an ambiguous correspondence into unique physical evidence.
        if not (_visible_height(a[i]) and _visible_height(b[j])):
            continue
        pixel_pin = _roi_observation(cameras.get(edge.camera),shared_rois[i][1],independent_rois[j][1])
        if pixel_pin:
            pairs.append(replace(edge,roi_rgb_sha256=pixel_pin))
    return TrackAgreement(shared,independent,snapshot.content_sha256,
                          tuple(sorted(pairs,key=lambda p:(p.shared_actor_id,p.independent_actor_id))))


def _visible_height(actor):
    z = actor.center_xyz[2]
    half = actor.size_wlh[2]/2
    return min(_EGO_PROXY_HEIGHT_M,z+half)-max(0.,z-half)>=_MIN_VERTICAL_OVERLAP_M


def _roi_observation(rgb,a,b):
    """Reject absent, border-only and blank regions, not infer semantic identity."""
    if rgb is None:
        return None
    h,w,_ = rgb.shape
    x0,y0 = ceil(max(a[0],b[0])*w),ceil(max(a[1],b[1])*h)
    x1,y1 = floor(min(a[2],b[2])*w),floor(min(a[3],b[3])*h)
    if x1-x0<4 or y1-y0<4:
        return None
    samples = rgb[y0:y1,x0:x1,:].reshape(-1,3)
    nonblack = (samples>3).any(axis=1)
    if nonblack.mean()<.8:
        return None
    lo,hi = np.quantile(samples[nonblack],(.1,.9),axis=0)
    if float((hi-lo).max())<8.:
        return None
    return sha256(samples.tobytes()).hexdigest()


def _indexed(table,actors,regions):
    indexed = {a.object_id:a for a in actors}
    if (len(indexed)!=len(actors) or indexed.keys()!=set(table.actor_ids) or not regions.keys()<=indexed.keys()
            or actor_fingerprint(actors)!=table.actors_sha256):
        raise ValueError('Association cannot substitute actors behind a bound gap table')
    for camera,roi in regions.values():
        if not camera or len(roi)!=4 or not (0<=roi[0]<roi[2]<=1 and 0<=roi[1]<roi[3]<=1):
            raise ValueError('Expected normalized nonempty image-backed actor regions')
    return indexed


def _match(a,b,camera,roi,other,times):
    area = _iou(roi,other)
    relationship = _metric_relationship(a,b)
    if area<_MIN_ROI_IOU or relationship is None:
        return None
    dx,dy,vx,vy,distance,limit = relationship
    future = tuple(hypot(dx+vx*t,dy+vy*t) for t in times[1:])
    return TrackMatch(a.object_id,b.object_id,camera,area,distance,future,limit)


def _metric_relationship(a,b):
    if abs(a.center_xyz[2]-b.center_xyz[2])>_MAX_Z_DIFFERENCE_M:
        return None
    if any(not .5<=x/y<=2. for x,y in zip(a.size_wlh,b.size_wlh,strict=True)):
        return None
    dx,dy = np.subtract(a.center_xyz[:2],b.center_xyz[:2])
    vx,vy = np.subtract(a.velocity_xy,b.velocity_xy)
    distance = hypot(dx,dy)
    limit = min(1.,max(.35,.6*min(*a.size_wlh[:2],*b.size_wlh[:2])))
    if distance>limit or hypot(vx,vy)>_MAX_VELOCITY_DIFFERENCE_MPS:
        return None
    return dx,dy,vx,vy,distance,limit


def _iou(a,b):
    dx = max(0.,min(a[2],b[2])-max(a[0],b[0]))
    dy = max(0.,min(a[3],b[3])-max(a[1],b[1]))
    inter = dx*dy
    return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)
