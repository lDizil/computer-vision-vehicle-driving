"""Measure prediction displacement only on a frozen reference-trajectory sample."""

from collections import Counter
from math import hypot

from .diagnostics_io import array, canonical_sha256, enum, fraction, keyed_rows, label, number, obj, sha256, versioned


OFFSETS_S = (.5, 1., 1.5, 2., 2.5)


def l2_report(protocol, rows):
    protocol = versioned(protocol)
    source = label(protocol.get('reference_source'), 'reference_source')
    source_digest = sha256(protocol.get('reference_sha256'), 'reference_sha256')
    coordinates = label(protocol.get('coordinate_system'), 'coordinate_system')
    scope = enum(protocol.get('scope'), ('pilot', 'official', 'diagnostic'), 'scope')
    planned = keyed_rows(array(protocol.get('windows'), 'windows'), 'window_id')
    observed = keyed_rows(rows, 'window_id')
    if not observed.keys() <= planned.keys():
        raise ValueError('trajectory evidence outside the declared evaluation sample')
    points = {offset: [] for offset in OFFSETS_S}
    coverage = Counter()
    per_window = []
    for window, expected in planned.items():
        observation = sha256(expected.get('observation_sha256'), 'observation_sha256')
        origin = sha256(expected.get('coordinate_frame_sha256'), 'coordinate_frame_sha256')
        status, errors = _distances(observed.get(window), observation, origin, source_digest)
        coverage[status] += 1
        if errors is not None:
            for offset, error in zip(OFFSETS_S, errors):
                points[offset].append(error)
        per_window.append({'window_id': window, 'status': status, 'l2_m': errors})
    all_points = [distance for values in points.values() for distance in values]
    return {'schema_version': 1, 'scope': scope, 'protocol_sha256': canonical_sha256(protocol),
            'reference_source': source, 'reference_sha256': source_digest, 'coordinate_system': coordinates,
            'offsets_s': OFFSETS_S, 'coverage': fraction(coverage['paired'], len(planned)),
            'coverage_by_reason': dict(coverage), 'per_offset': [{
                't_s': offset, 'samples': len(values), 'mean_l2_m': _mean(values)} for offset, values in points.items()],
            'all_offsets': {'samples': len(all_points), 'mean_l2_m': _mean(all_points)}, 'windows': per_window}


def _distances(row, observation, origin, source_digest):
    if row is None:
        return 'missing_window', None
    if sha256(row.get('observation_sha256'), 'observation_sha256') != observation:
        return 'observation_mismatch', None
    if row.get('reference') is None or row.get('prediction') is None:
        return 'missing_reference' if row.get('reference') is None else 'missing_prediction', None
    prediction = obj(row['prediction'], 'prediction')
    reference = obj(row['reference'], 'reference')
    if sha256(reference.get('source_sha256'), 'source_sha256') != source_digest:
        return 'reference_source_mismatch', None
    if any(sha256(data.get('coordinate_frame_sha256'), 'coordinate_frame_sha256') != origin
           for data in (prediction, reference)):
        return 'coordinate_frame_mismatch', None
    pred, target = (_positions(data.get('points')) for data in (prediction, reference))
    if pred is None or target is None:
        return 'incomplete_offsets', None
    return 'paired', [hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(pred, target)]


def _positions(points):
    lookup = {}
    for item in array(points, 'points'):
        p = obj(item, 'point')
        t = number(p.get('t_s'), 'point.t_s')
        if t in lookup or t not in OFFSETS_S:
            raise ValueError('L2 requires each exact prespecified timestamp once; no implicit interpolation')
        lookup[t] = number(p.get('x_m'), 'point.x_m'), number(p.get('y_m'), 'point.y_m')
    return [lookup[t] for t in OFFSETS_S] if lookup.keys() == set(OFFSETS_S) else None


def _mean(values):
    return sum(values) / len(values) if values else None
