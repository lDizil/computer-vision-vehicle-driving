"""One exact-frame visual cache; the temporal decoder is always reset and rerun."""

import sys
import threading
import weakref
from collections import Counter, OrderedDict
from dataclasses import dataclass

import numpy as np
from carla_adapter import (
    _S,
    HEIGHT,
    LOW_SIZE,
    SURROUND_ORDER,
    WIDTH,
    CameraSnapshot,
    EgoMotion,
    SensorObservation,
    SurroundView,
    _snapshot_id,
    _ue_transform,
)
from PIL import Image


@dataclass
class Pair:
    previous: object
    current: object
    calls: int = 0
    features: object = None
    prepared: object = None
    previous_entry: object = None


@dataclass
class Entry:
    snapshot: weakref.ReferenceType
    features: object
    prepared: object
    nbytes: int
    versions: tuple


def cache_features(model, *, reuse_inputs=False, capacity_bytes=1024**3):
    if capacity_bytes <= 0:
        raise ValueError("expected a positive feature cache budget")
    observer = model.observer
    detector = observer.legacy_capture._runtime.base.detector
    extract = detector.extract_feat
    observe = observer.observe
    cache = OrderedDict()
    scope = threading.local()
    counters = model.reuse_counts = Counter()
    model.reset_profile_cache = cache.clear
    last = None

    def versions(features):
        # Inference-mode tensors do not expose a mutation counter.
        return tuple(None if t.is_inference() else t._version for t in features)

    def store(pair):
        size = sum(t.numel() * t.element_size() for t in pair.features)
        if size > 96 * 1024**2:
            return
        if pair.prepared is not None:
            size += pair.prepared[0]["img"].nbytes
        if size > capacity_bytes:
            return
        retained = sum(x.nbytes for x in cache.values())
        while len(cache) >= 10 or retained + size > capacity_bytes:
            retained -= cache.popitem(last=False)[1].nbytes
        current = pair.current
        cache[current.content_sha256] = Entry(
            weakref.ref(current), pair.features, pair.prepared, size, versions(pair.features)
        )
        counters["peak_payload_bytes"] = max(counters["peak_payload_bytes"], retained + size)

    def with_history(previous, current):
        nonlocal last
        if last is not None and (current.rig_id != last[0] or current.ref_time_us <= last[1]):
            cache.clear()
        last = current.rig_id, current.ref_time_us
        for key in list(cache):
            if cache[key].snapshot() is None:
                del cache[key]
        pair = scope.state = Pair(previous, current)
        entry = cache.pop(previous.content_sha256, None)
        if entry is not None and entry.snapshot() is previous and versions(entry.features) == entry.versions:
            pair.previous_entry = entry
        try:
            result = observe(previous, current)
            if pair.calls == 2 and (not reuse_inputs or pair.prepared is not None):
                store(pair)
            return result
        except Exception:
            cache.clear()
            raise
        finally:
            del scope.state

    def with_features(img, return_depth=False, metas=None):
        pair = getattr(scope, "state", None)
        if pair is None or return_depth or metas is not None:
            return extract(img, return_depth, metas)
        pair.calls += 1
        if pair.calls == 1 and pair.previous_entry is not None:
            counters["hits"] += 1
            return pair.previous_entry.features
        counters["computations"] += 1
        features = extract(img)
        if pair.calls == 2:
            pair.features = features
        return features

    if reuse_inputs:
        adapter = sys.modules["metric_observer"]
        prepare = adapter._camera_batch

        def with_prepared(snapshot, prep):
            pair = getattr(scope, "state", None)
            if pair is None:
                return prepare(snapshot, prep)
            if snapshot is pair.previous and pair.previous_entry is not None:
                counters["input_hits"] += 1
                return pair.previous_entry.prepared
            prepared = prepare(snapshot, prep)
            if snapshot is pair.current:
                pair.prepared = prepared
            return prepared

        adapter._camera_batch = with_prepared
    observer.observe = with_history
    detector.extract_feat = with_features


def parallel_snapshot(model):
    import carla_adapter

    def convert(item):
        direction, calib, raw = item
        image = Image.frombytes("RGB", (WIDTH, HEIGHT), raw, "raw", "BGRX")
        high = SurroundView(direction, calib, np.asarray(image))
        low = SurroundView(
            direction, calib.resized(*LOW_SIZE), np.asarray(image.resize(LOW_SIZE, Image.Resampling.LANCZOS))
        )
        return high, low

    def convert_bundle(packet, rig, rig_id):
        stamp = packet.stamp
        pose = _S @ _ue_transform(packet.navigation.pose_xyz_rpy_ue) @ _S
        vx, vy, ax, ay = packet.navigation.motion_ue
        motion = EgoMotion(vx, -vy, ax, -ay)
        pairs = model._profile_pool.map(convert, zip(SURROUND_ORDER, rig, packet.bgra, strict=True))
        high, low = zip(*pairs, strict=True)
        args = (_snapshot_id(stamp), stamp.sim_us, pose, motion)
        return SensorObservation(
            stamp,
            packet.sha256,
            CameraSnapshot(*args, high, rig_id=rig_id),
            CameraSnapshot(*args, low, rig_id=rig_id),
        )

    carla_adapter._snapshot_pair = convert_bundle
