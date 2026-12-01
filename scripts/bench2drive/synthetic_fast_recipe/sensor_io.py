from dataclasses import asdict
import json

import numpy as np

from carla_wire import CAMERA_NAMES
from hybrid_drive.contracts.motion import EgoMotion
from hybrid_drive.contracts.sensors import CameraSnapshot, SURROUND_ORDER, SurroundView
from hybrid_drive.geometry.camera import CameraCalibration

PAIR_SHAPE = (2, 6, 216, 384, 3)


def snapshot_record(snap):
    return {
        'id': snap.snapshot_id,
        'rig': snap.rig_id,
        'time_us': snap.ref_time_us,
        'ego_to_world': snap.ego_to_world.tolist(),
        'motion': None if snap.motion is None else asdict(snap.motion),
        'max_skew_us': snap.max_skew_us,
        'hash': snap.content_sha256,
        'cameras': [{
            'name': v.calibration.name,
            'intrinsic': v.calibration.intrinsic.tolist(),
            'ego_to_camera': v.calibration.ego_to_camera.tolist(),
            'near_m': v.calibration.near_m,
            'time_us': v.capture_us,
        } for v in snap.views],
    }


def sensor_arrays(previous, current):
    if not isinstance(previous, CameraSnapshot) or not isinstance(current, CameraSnapshot):
        raise TypeError('Expected two canonical CameraSnapshot objects')
    if current.ref_time_us - previous.ref_time_us != 500_000 or current.rig_id != previous.rig_id:
        raise ValueError('Capture must be a causal 0.5s, same-rig sensor pair')
    snapshots = (previous, current)
    if any(tuple(v.calibration.name for v in s.views) != CAMERA_NAMES for s in snapshots):
        raise ValueError('Unexpected six-camera order')
    pixels = np.array([[v.rgb for v in s.views] for s in snapshots])
    if pixels.shape != PAIR_SHAPE or pixels.dtype != np.uint8:
        raise ValueError('Expected six 384x216 RGB views per snapshot')
    return pixels, [snapshot_record(s) for s in snapshots]


def write_pair(path, pixels, frames):
    # No object arrays, no hidden fields or target data in this sensor artifact.
    raw_json = json.dumps(frames, sort_keys=True, allow_nan=False).encode('utf-8')
    np.savez(path, rgb=pixels, payload=np.frombuffer(raw_json, dtype=np.uint8))


def read_pair(path):
    if path.is_symlink() or not 1 <= path.stat().st_size <= 4 * 1024 * 1024:
        raise ValueError('Unexpected staged sensor file')
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {'rgb', 'payload'}:
            raise ValueError('Expected two unannotated sensor fields')
        pixels = data['rgb']
        payload = data['payload']
    if pixels.shape != PAIR_SHAPE or pixels.dtype != np.uint8 or payload.dtype != np.uint8 or payload.size > 32768:
        raise ValueError('Unexpected sensor shape')
    return tuple(_snapshot(meta, images) for meta, images in zip(json.loads(payload.tobytes()), pixels, strict=True))


def _snapshot(meta, images):
    views = []
    for direction, expected, p, rgb in zip(SURROUND_ORDER, CAMERA_NAMES, meta['cameras'], images, strict=True):
        if p['name'] != expected:
            raise ValueError('Staged camera order changed')
        calibration = CameraCalibration(expected, 384, 216, p['intrinsic'], p['ego_to_camera'], near_m=p['near_m'])
        views.append(SurroundView(direction, calibration, rgb, capture_us=p['time_us']))
    motion = None if meta['motion'] is None else EgoMotion(**meta['motion'])
    snap = CameraSnapshot(meta['id'], meta['time_us'], meta['ego_to_world'], motion, views,
                          rig_id=meta['rig'], max_skew_us=meta['max_skew_us'])
    if snap.content_sha256 != meta['hash']:
        raise ValueError('Sensor metadata or pixels changed during staging')
    return snap
