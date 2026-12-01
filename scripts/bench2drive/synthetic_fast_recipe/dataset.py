"""Boundary for joining a frozen split and labels; used only by fit/scoring."""

from common import PROTOCOL, PROTOCOL_PATH, ROOT, read_json, read_tensors, sha_file


def load_capture(split):
    n = PROTOCOL['split_counts'][split]
    path = ROOT / 'features' / f'{split}.safetensors'
    manifest_path = path.with_suffix('.json')
    manifest = read_json(manifest_path)
    if (manifest['split'] != split or manifest['count'] != n or len(manifest['observations']) != n
            or manifest['protocol_sha256'] != sha_file(PROTOCOL_PATH)):
        raise ValueError('Frozen capture does not match the preregistered split')
    capture = read_tensors(path, manifest['features_sha256'])
    if (set(capture) != {'features', 'visible'} or capture['features'].shape != (n, 773, 32, 32)
            or capture['visible'].shape != (n, 32, 32)):
        raise ValueError('Unexpected frozen feature shape')
    return capture, manifest


def load_targets(split, capture):
    path = ROOT / 'supervision' / f'{split}.json'
    payload = read_json(path)
    if (payload['split'] != split or payload['observations_sha256'] != capture['observations_sha256']
            or len(payload['samples']) != capture['count']):
        raise ValueError('Supervision does not match the frozen capture')
    labels = []
    for i, (row, current_hash) in enumerate(zip(payload['samples'], capture['observations'], strict=True)):
        if row['index'] != i or row['current_sha256'] != current_hash:
            raise ValueError('Supervision record is not bound to the current snapshot')
        frame = row['targets']
        if not isinstance(frame['boxes'], list) or not 0 < frame['next_dt_s'] <= 1:
            raise ValueError('Unexpected bounded target structure')
        if len({box['instance_id'] for box in frame['boxes']}) != len(frame['boxes']):
            raise ValueError('Annotations must have distinct object ids within each sample')
        labels.append(frame)
    return labels, sha_file(path)
