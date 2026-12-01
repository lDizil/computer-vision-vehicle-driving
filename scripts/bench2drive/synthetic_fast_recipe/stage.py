from hashlib import sha256
from pathlib import Path
from time import perf_counter

import synthetic_fast_corpus as corpus

from common import PROTOCOL, ROOT, local_guard, read_json, sha_file, split_args, test_is_locked, write_json
from sensor_io import sensor_arrays, write_pair


def stage(split):
    local_guard()
    if split == 'test':
        test_is_locked()
    start = perf_counter()
    dest = ROOT / 'observations' / split
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path = dest / 'manifest.json'
    label_path = ROOT / 'supervision' / f'{split}.json'
    if manifest_path.exists() or label_path.exists():
        raise ValueError(f'Won’t overwrite the staged {split} split.')
    corpus_path = Path(corpus.__file__)
    generator = {'module': corpus_path.name, 'sha256': sha_file(corpus_path)}
    observations = []
    supervision = []
    existing = set()
    for other in PROTOCOL['split_counts']:
        if other != split and (manifest := ROOT / 'observations' / other / 'manifest.json').exists():
            checked = read_json(manifest)
            if checked['generator'] != generator:
                raise ValueError('Corpus source changed across splits')
            existing.update(row['rgb_sha256'] for row in checked['samples'])
    for index in range(PROTOCOL['split_counts'][split]):
        previous, current, labels = corpus.make_example(split, index)
        pixels, frames = sensor_arrays(previous, current)
        rgb_sha = sha256(pixels.tobytes()).hexdigest()
        if rgb_sha in existing:
            raise ValueError('RGB temporal pair duplicated within/across splits')
        existing.add(rgb_sha)
        filename = f'{index:03d}.npz'
        write_pair(dest / filename, pixels, frames)
        observations.append({
            'index': index, 'array': filename, 'sensor_file_sha256': sha_file(dest / filename),
            'rgb_sha256': rgb_sha, 'previous_sha256': previous.content_sha256, 'current_sha256': current.content_sha256,
        })
        supervision.append({'index': index, 'current_sha256': current.content_sha256, 'targets': labels})
        if (index + 1) % 16 == 0:
            print(f'stage {split} {index+1}/{PROTOCOL["split_counts"][split]} {perf_counter()-start:.1f}s')
    write_json(manifest_path, {'split': split, 'generator': generator, 'samples': observations})
    write_json(label_path, {'split': split, 'observations_sha256': sha_file(manifest_path), 'samples': supervision})
    print(f'staged {split}: observations={sha_file(manifest_path)} supervision={sha_file(label_path)} '
          f'{perf_counter()-start:.1f}s')


if __name__ == '__main__':
    stage(split_args())
