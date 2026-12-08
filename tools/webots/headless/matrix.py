"""Resume the frozen headless study without reinterpreting a started episode."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from os import environ
from pathlib import Path
import subprocess
import time


RUNNER = Path(__file__).with_name('guest_study.sh')
PHYSICAL = {'completed', 'agent_failure'}


def keys(data):
    for seed in data['seeds']:
        for route in data['routes']:
            for mode in data['modes']:
                yield route['route_id'], seed, mode


def pending(plan, root):
    for route, seed, mode in keys(plan):
        key = root / 'episodes' / route / str(seed) / mode
        attempts = sorted(key.glob('attempt-*'))
        if not attempts:
            yield route, seed, mode, 'pending'
        else:
            record = attempts[-1] / 'attempt.json'
            status = read_json(record).get('status') if record.is_file() else 'incomplete'
            yield route, seed, mode, status


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def note(stream, route, seed, mode, status, **facts):
    point = {'utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
             'route': route, 'seed': seed, 'mode': mode, 'status': status, **facts}
    stream.write(json.dumps(point, sort_keys=True, ensure_ascii=False) + '\n')
    stream.flush()


def run(input_dir, state, run_name, limit=None):
    root = state/'runs'/run_name
    data = read_json(root/'manifest.json')
    digest = sha256((root/'manifest.json').read_bytes()).hexdigest()
    if (read_json(root/'manifest-integrity.json') != {'manifest_sha256':digest}
            or data['stand'].get('local_renderer') != 'xvfb-mesa-llvmpipe'):
        raise ValueError('Run plan is not a sealed headless manifest')
    progress = state/f'{run_name}-queue.jsonl'
    stop = state/f'{run_name}-stop-after-current'
    env = {k:v for k,v in environ.items() if k != 'DISPLAY'}
    with progress.open('a', encoding='utf-8') as journal:
        started = 0
        for route, seed, mode, status in pending(data, root):
            if stop.exists() or limit is not None and started == limit:
                break
            if status != 'pending':
                continue
            opened = time.monotonic()
            note(journal, route, seed, mode, 'start', manifest_sha256=digest)
            result = subprocess.run(['/bin/bash', str(RUNNER), str(input_dir), str(state), 'run', run_name,
                                     route, str(seed), mode], env=env, check=False)
            started += 1
            key = root/'episodes'/route/str(seed)/mode/'attempt-0001'/'attempt.json'
            result_status = read_json(key).get('status') if key.is_file() else 'no_finalized_episode'
            note(journal, route, seed, mode, result_status, rc=result.returncode, wall_s=time.monotonic()-opened)
            if result.returncode or result_status not in PHYSICAL:
                return 2
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--run', choices=('dev','final'), default='final')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error('the attempt limit must be positive')
    return run(args.input.resolve(strict=True), args.state.resolve(strict=True), args.run, args.limit)


if __name__ == '__main__':
    raise SystemExit(main())
