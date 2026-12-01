"""Candidate-conditioned RGB reprojection with explicitly unsupported pixels.

The only carried RGB is sampled from the observed camera on a flat road
hypothesis. Detected foreground is masked and projected as boxes; missed
foreground or nonplanar surfaces can still ghost. This is not a new exposure.
"""

from dataclasses import dataclass, field
from hashlib import sha256
from itertools import product
import json
from math import atan2, cos, remainder, sin, tau

import numpy as np

from hybrid_drive.contracts.sensors import CameraSnapshot
from hybrid_drive.fast.scene_payload import FastScene
from hybrid_drive.geometry.rigid import invert_pose


_MAX_PIXELS = 640 * 480
_CORNERS = np.array(tuple(product((-.5, .5), repeat=3)))
_EDGES = tuple((a, a ^ d) for a in range(8) for d in (1, 2, 4) if a < (a ^ d))


@dataclass(frozen=True)
class ProjectedActor:
    actor_id: str
    roi_xyxy: tuple[int, int, int, int]


@dataclass(frozen=True, eq=False)
class FutureView:
    camera: str
    width: int
    height: int
    actors: tuple[ProjectedActor, ...]
    _rgb: bytes = field(repr=False)
    _road_support: bytes = field(repr=False)
    _lane_support: bytes = field(repr=False)

    @property
    def rgb(self) -> np.ndarray:
        return np.frombuffer(self._rgb, np.uint8).reshape(self.height, self.width, 3)

    @property
    def road_support(self) -> np.ndarray:
        return np.frombuffer(self._road_support, np.bool_).reshape(self.height, self.width)

    @property
    def lane_support(self) -> np.ndarray:
        return np.frombuffer(self._lane_support, np.bool_).reshape(self.height, self.width)


@dataclass(frozen=True, eq=False)
class ProjectedFuture:
    snapshot_sha256: str
    scene_sha256: str
    plan_sha256: str
    candidate_id: str
    horizon_s: float
    views: tuple[FutureView, ...]
    content_sha256: str


def render_projected_future(
    snapshot: CameraSnapshot, scene: FastScene, candidate_id: str, sample_index: int,
) -> ProjectedFuture:
    """Render six pose-conditioned hypotheses, not a recording or clearance claim."""
    _bind(snapshot, scene)
    candidates = {candidate.candidate_id:candidate for candidate in scene.plan.candidates}
    if candidate_id not in candidates:
        raise ValueError('Expected an actual candidate of the bound Fast plan')
    trajectory = candidates[candidate_id].trajectory
    if type(sample_index) is not int or not 0 <= sample_index < trajectory.num_poses:
        raise ValueError('Future preview must land exactly on a candidate sample')
    horizon = float(trajectory.times_s[sample_index])
    x, y, heading = trajectory.poses[sample_index]
    c, s = cos(heading), sin(heading)
    future_to_current = np.array([[c,-s,0.,x],[s,c,0.,y],[0.,0.,1.,0.],[0.,0.,0.,1.]])
    current_to_future = invert_pose(future_to_current)
    views = tuple(_render(view, scene, horizon, future_to_current, current_to_future) for view in snapshot.views)
    body = json.dumps({
        'schema':'mv-projected-future-v1','source':snapshot.content_sha256,'scene':scene.content_sha256,
        'plan':scene.plan.candidates_hash,'candidate':candidate_id,'time':horizon,
        'views':[(v.camera,v.width,v.height,[(a.actor_id,a.roi_xyxy) for a in v.actors]) for v in views],
    },sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    digest = sha256(body)
    for view in views:
        digest.update(view._rgb)
        digest.update(view._road_support)
        digest.update(view._lane_support)
    return ProjectedFuture(snapshot.content_sha256,scene.content_sha256,scene.plan.candidates_hash,
                           candidate_id,horizon,views,digest.hexdigest())


def _bind(snapshot, scene):
    if (snapshot.snapshot_id,snapshot.content_sha256,snapshot.ref_time_us) != (
            scene.snapshot_id,scene.snapshot_sha256,scene.ref_time_us):
        raise ValueError('Future preview cannot use another source observation')
    pose = scene.plan.reference_pose
    matrix = snapshot.ego_to_world
    observed_heading = atan2(matrix[1,0],matrix[0,0])
    if max(abs(pose.x-matrix[0,3]),abs(pose.y-matrix[1,3]),abs(remainder(pose.heading-observed_heading,tau)))>1e-9:
        raise ValueError('Future camera pose does not share the captured reference frame')
    if any(v.calibration.width*v.calibration.height>_MAX_PIXELS for v in snapshot.views):
        raise ValueError('Resize with matching calibration before producing a future preview')


def _render(view, scene, horizon, future_to_current, current_to_future):
    cal = view.calibration
    e2c = cal.ego_to_camera
    target_e2c = e2c @ current_to_future
    c2ref = future_to_current @ invert_pose(e2c)
    yy,xx = np.indices((cal.height,cal.width),dtype=np.float64)
    rays = np.stack((xx,yy,np.ones_like(xx)),axis=-1) @ (c2ref[:3,:3] @ np.linalg.inv(cal.intrinsic)).T
    origin = c2ref[:3,3]
    down = rays[...,2]<-1e-8
    intersection = np.divide(-origin[2],rays[...,2],out=np.zeros_like(xx),where=down)
    valid = down & (intersection>=cal.near_m)
    points = origin + np.where(valid,intersection,0.)[...,None]*rays
    road = scene.road
    rr = (points[...,0]-road.grid.x_min)/road.grid.step_m
    cc = (points[...,1]-road.grid.y_min)/road.grid.step_m
    valid &= (rr>=0.)&(rr<road.grid.rows)&(cc>=0.)&(cc<road.grid.cols)
    rr = np.clip(rr,0,road.grid.rows-1).astype(np.intp)
    cc = np.clip(cc,0,road.grid.cols-1).astype(np.intp)
    valid &= road.known[rr,cc] & (road.drivable[rr,cc]>=.5)

    camera = points @ e2c[:3,:3].T + e2c[:3,3]
    valid &= camera[...,2]>=cal.near_m
    pixels = (camera @ cal.intrinsic.T)[...,:2]/np.where(valid,camera[...,2],1.)[...,None]
    valid &= (pixels[...,0]>=0)&(pixels[...,0]<=cal.width-1)&(pixels[...,1]>=0)&(pixels[...,1]<=cal.height-1)
    sx = np.clip(np.rint(pixels[...,0]),0,cal.width-1).astype(np.intp)
    sy = np.clip(np.rint(pixels[...,1]),0,cal.height-1).astype(np.intp)
    observed = view.rgb[sy,sx]
    valid &= np.any(observed!=0,axis=-1)  # Do not carry black rectification borders.

    past_occlusion = np.zeros(valid.shape,dtype=bool)
    actors = []
    for actor in scene.boxes:
        original = _rectangle(actor,0.,e2c,cal)
        if original is not None:
            left,top,right,bottom = original
            past_occlusion[top:bottom,left:right] = True
        target = _rectangle(actor,horizon,target_e2c,cal)
        if target is not None:
            left,top,right,bottom = target
            valid[top:bottom,left:right] = False
            actors.append(ProjectedActor(actor.object_id,target))
    valid &= ~past_occlusion[sy,sx]
    rgb = np.zeros_like(observed)
    rgb[valid] = observed[valid]
    lane = valid & (road.lane_divider[rr,cc]>=.5)
    return FutureView(cal.name,cal.width,cal.height,tuple(actors),rgb.tobytes(),valid.tobytes(),lane.tobytes())


def _rectangle(actor, horizon, e2c, cal):
    """A conservative viewport rectangle after clipping cuboid edges to the near plane."""
    width,length,height = actor.size_wlh
    c,s = cos(actor.yaw),sin(actor.yaw)
    center = np.asarray(actor.center_xyz)+np.array([*actor.velocity_xy,0.])*horizon
    rotation = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    vertices = (_CORNERS*np.array([length,width,height])) @ rotation.T + center
    points = vertices @ e2c[:3,:3].T+e2c[:3,3]
    near = cal.near_m
    clipped = [point for point in points if point[2]>=near]
    for a,b in _EDGES:
        p,q = points[a],points[b]
        if (p[2]>=near)!=(q[2]>=near):
            clipped.append(p+(q-p)*(near-p[2])/(q[2]-p[2]))
    if not clipped:
        return None
    projected = np.stack(clipped) @ cal.intrinsic.T
    xy = projected[:,:2]/projected[:,2,None]
    lb = np.floor(xy.min(axis=0))
    ub = np.ceil(xy.max(axis=0))+1.
    left,top = (int(x) for x in np.clip(lb,0,(cal.width,cal.height)))
    right,bottom = (int(x) for x in np.clip(ub,0,(cal.width,cal.height)))
    return (left,top,right,bottom) if right>left and bottom>top else None
