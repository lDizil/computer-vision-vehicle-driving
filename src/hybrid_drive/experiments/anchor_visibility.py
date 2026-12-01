"""Localize the initial forecast from the actually mounted camera rig."""

from math import cos, sin

import numpy as np

from hybrid_drive.geometry.rigid import invert_pose
from hybrid_drive.neural.scene_bridge import _CORNER_SIGNS, _visible_roi
from hybrid_drive.safety.timed_contact import actor_fingerprint


def unresolved_anchor_boxes(contacts, actors, snapshot):
    if (contacts.snapshot_id!=snapshot.snapshot_id or contacts.ref_time_s!=snapshot.ref_time_us/1e6
            or contacts.actors_sha256!=actor_fingerprint(actors)):
        raise ValueError('Anchor observability must be measured on the same captured forecast')
    anchored={name for name,gap in zip(contacts.actor_ids,contacts.gaps[0,:,0],strict=True) if gap<=0.}
    if not anchored:
        return {}
    cameras=[(v.calibration,invert_pose(v.calibration.ego_to_camera)[:3,3]) for v in snapshot.views]
    findings={}
    for actor in actors:
        if actor.object_id not in anchored:
            continue
        c,s=cos(actor.yaw),sin(actor.yaw)
        R=np.array(((c,-s,0.),(s,c,0.),(0.,0.,1.)))
        w,l,h=actor.size_wlh
        bounds=np.array([l,w,h])/2
        inside=[]
        for cam,origin in cameras:
            displacement=(origin-actor.center_xyz)@R
            if np.all(bounds-np.abs(displacement)>cam.near_m):
                inside.append(cam.name)
        if not inside:
            continue
        corners=(np.asarray(_CORNER_SIGNS)*(l,w,h))@R.T+actor.center_xyz
        localized=False
        for cam,_ in cameras:
            if cam.name in inside:
                continue
            projection=_visible_roi(corners,cam)
            if projection is not None:
                x0,y0,x1,y1=projection[0]
                if 0.<x0<x1<1. and 0.<y0<y1<1.:
                    localized=True
                    break
        if not localized:
            # A crop whose camera is inside a forecast solid does not locate
            # that solid. Do not call it the ego car or discard future entries.
            findings[actor.object_id]=tuple(inside)
    return findings
