"""Normalize the dimensions carried by the pinned Sparse4D capture adapter."""

from dataclasses import replace
from math import atan2, cos, sin

import numpy as np

from hybrid_drive.contracts.sensors import CameraSnapshot
from hybrid_drive.geometry.rigid import invert_pose
from hybrid_drive.fast.forecast_proposals import ForecastObject


_PINNED_RUNTIME = 'mv-sparse4dv3-aligned-trace-runtime-v1'
_PINNED_SOURCE = '4ec96edf0e7d9e80fbd75ef22e1d51a937d3a750'
_PINNED_DECODER = '00191461b00aa8ca8dfd8d1fb0b3ae83dd09b96ab7dac822a660c63280fa18c0'
_SCREEN_CLASSES = frozenset(('car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier'))


def canonical_sparse4d_size(native_length_width_height):
    # Sparse4D output_to_nusc_box takes [1, 0, 2] for width/length/height.
    # Its yaw already points along the length axis; do not rotate it again.
    length,width,height = native_length_width_height
    return width,length,height


class CanonicalSparse4DObserver:
    """Repair the specific legacy capture of decoded LWH in a WLH field.

    This is not a class/shape heuristic and is never applied to canonical
    observers. Positions, orientations, measured velocity and IDs are unchanged.
    """

    def __init__(self,legacy_capture,*,build_frame_batch=None):
        if build_frame_batch is not None and not callable(build_frame_batch):
            raise TypeError('Expected the trusted single-frame geometry adapter')
        self.legacy_capture=legacy_capture
        self._build_frame_batch=build_frame_batch

    @property
    def provides_screen_proposals(self):
        return self._build_frame_batch is not None

    def observe_screen_proposals(self,current):
        # A reset single-shot decoder supplies geometry proposals only. No
        # model velocity or missing detection is trusted as stationary/clear.
        if self._build_frame_batch is None or not isinstance(current,CameraSnapshot):
            raise ValueError('This observer has no calibrated single-frame adapter')
        runtime=self.legacy_capture._runtime
        pins=runtime.pins
        if not _is_native_lwh(pins):
            raise ValueError('Single-frame proposals require the pinned Sparse4D decoder')
        inputs,ref_to_ego=self._build_frame_batch(current)
        invert_pose(ref_to_ego)  # Check the adapter returned a valid rigid pose.
        ref_to_ego=np.asarray(ref_to_ego)
        runtime.reset()
        try:
            rows=runtime.predict(inputs)
        finally:
            runtime.reset()
        proposals=[]
        seen=set()
        for row in rows:
            cid,prob=row['track_id'],row['class_prob']
            if type(cid) is not int or cid<0 or cid in seen:
                raise ValueError('Invalid native decoder identity')
            seen.add(cid)
            if row['class'] not in _SCREEN_CLASSES or not .2<=prob<=1.:
                continue
            box=np.asarray(row['box'],dtype=float)
            if box.shape!=(10,) or not np.isfinite(box[:7]).all() or (box[3:6]<=0.).any():
                continue
            xyz=ref_to_ego[:3,:3]@box[:3]+ref_to_ego[:3,3]
            direction=ref_to_ego[:3,:3]@[cos(box[6]),sin(box[6]),0.]
            if (np.abs(xyz)>10_000.).any() or (box[3:6]>100.).any():
                continue
            proposals.append(ForecastObject(f'screen-{cid}',tuple(map(float,xyz)),
                tuple(map(float,canonical_sparse4d_size(box[3:6]))),
                atan2(direction[1],direction[0]),(0.,0.),float(prob)))
        return tuple(proposals),current.content_sha256

    def observe(self,previous,current):
        actors,audit = self.legacy_capture.observe(previous,current)
        runtime = audit.get('runtime',{})
        if (audit.get('schema')!='mv-independent-metric-pair-v1' or 'canonical_size_order' in audit
                or not _is_native_lwh(runtime)):
            raise ValueError('The LWH correction is bound to the pinned raw Sparse4D decoder')
        if audit.get('current_snapshot_sha256')!=current.content_sha256 or audit.get('previous_snapshot_sha256')!=previous.content_sha256:
            raise ValueError('The original observation packet is not the current captured pair')
        records={row['object_id']:row for row in audit['actors']}
        if len(records)!=len(actors) or set(records)!={a.object_id for a in actors}:
            raise ValueError('The raw actor list and its capture provenance differ')
        result=[]
        details=[]
        for actor in actors:
            raw=records[actor.object_id]
            if not isinstance(actor,ForecastObject) or tuple(raw['size_wlh'])!=actor.size_wlh:
                raise ValueError('Cannot normalize a different raw actor')
            fixed=replace(actor,size_wlh=canonical_sparse4d_size(actor.size_wlh))
            result.append(fixed)
            details.append(raw|{'size_wlh':list(fixed.size_wlh),'native_size_lwh':list(actor.size_wlh)})
        return tuple(result),audit|{'actors':details,'canonical_size_order':'width,length,height'}


def _is_native_lwh(pins):
    return (pins.get('schema')==_PINNED_RUNTIME and pins.get('source_commit')==_PINNED_SOURCE
            and pins.get('trace_py_sha256')==_PINNED_DECODER and pins.get('decoder_output_unchanged') is True)
