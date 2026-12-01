"""Frozen sensor-only capture; never opens held-out/Scorer annotations."""

from pathlib import Path
import sys
from time import perf_counter

from hybrid_drive.assets.alignment_models import verify_alignment_vision
from hybrid_drive.fast.metric_bev import BevGrid, temporal_bev
from hybrid_drive.neural.native_scene_backbones import _native_runtime
from hybrid_drive.neural.pretrained_alignment import _load_vision, _vision_preprocessing
from hybrid_drive.neural.surround_features import SharedSurroundEncoder

from common import (MODEL_BASE, NATIVE_MANIFEST, PROTOCOL, PROTOCOL_PATH, ROOT, configure_torch, local_guard,
                    read_json, sha_file, split_args, test_is_locked, write_json, write_tensors)
from sensor_io import read_pair


def capture(split):
    local_guard(deny_supervision=True)
    if split == 'test':
        test_is_locked()
    start = perf_counter()
    torch = configure_torch()
    assets = MODEL_BASE / 'assets/alignment-backbones-v1'
    runtime = _native_runtime()
    path, provenance = verify_alignment_vision(assets)
    pin = NATIVE_MANIFEST['model_assets']['assets/alignment-backbones-v1/alignment-model-sources.json']
    if provenance['sources_sha256'] != pin:
        raise ValueError('Visual source must match the installed native release')
    source = provenance['source']
    backbone = _load_vision(path)
    if backbone.training or any(p.requires_grad or p.device.type != 'cpu' for p in backbone.parameters()):
        raise ValueError('Frozen encoder unexpectedly trainable or off-CPU')
    encoder = SharedSurroundEncoder(backbone, encoder_id=f"{source['repository']}@{source['revision']}")
    repo = Path(NATIVE_MANIFEST['repository'])
    dependencies = {}
    for name in ('neural.native_scene_backbones','neural.pretrained_alignment','neural.surround_features','fast.metric_bev'):
        relative = 'src/hybrid_drive/' + name.replace('.', '/') + '.py'
        actual = sha_file(Path(sys.modules['hybrid_drive.' + name].__file__))
        if actual != sha_file(repo / relative):
            raise ValueError(f'The loaded capture source differs from the native profile: {name}')
        dependencies[relative] = actual
    obs = ROOT / 'observations' / split
    manifest_path = obs / 'manifest.json'
    observations = read_json(manifest_path)
    n = PROTOCOL['split_counts'][split]
    if observations['split'] != split or len(observations['samples']) != n:
        raise ValueError('Unexpected disabled or different dataset split')
    dest = ROOT / 'features' / f'{split}.safetensors'
    record = dest.with_suffix('.json')
    if dest.exists() or record.exists():
        raise ValueError(f'Won’t overwrite captured {split} inputs.')
    grid = BevGrid()
    features = torch.empty((n, 773, grid.rows, grid.cols), dtype=torch.float16)
    visible = torch.empty((n, grid.rows, grid.cols), dtype=torch.bool)
    for index, row in enumerate(observations['samples']):
        path = obs / f'{index:03d}.npz'
        if row['index'] != index or row['array'] != path.name or sha_file(path) != row['sensor_file_sha256']:
            raise ValueError('Sensor split membership changed')
        previous, current = read_pair(path)
        if (previous.content_sha256, current.content_sha256) != (row['previous_sha256'], row['current_sha256']):
            raise ValueError('Unexpected causal observations')
        feature, support = temporal_bev(encoder.encode(current), encoder.encode(previous), grid)
        features[index], visible[index] = feature, support
        if not features[index].isfinite().all() or not visible[index].any():
            raise ValueError('Missing finite frozen features or coverage')
        if (index + 1) % 16 == 0:
            print(f'capture {split} {index+1}/{n} {perf_counter()-start:.1f}s')
    write_tensors(dest, {'features': features, 'visible': visible})
    write_json(record, {
        'split': split,
        'protocol_sha256': sha_file(PROTOCOL_PATH),
        'observations_sha256': sha_file(manifest_path),
        'features_sha256': sha_file(dest),
        'observations': [row['current_sha256'] for row in observations['samples']],
        'count': n,
        'generator': observations['generator'],
        'vision': provenance,
        'runtime': runtime,
        'preprocessing': _vision_preprocessing(),
        'source_sha256': dependencies,
    })
    print(f'captured {split}: features={sha_file(dest)} {perf_counter()-start:.1f}s')


if __name__ == '__main__':
    capture(split_args())
