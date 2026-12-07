"""Join a prepared one-use model socket to one sealed Webots episode."""

import argparse
import json
from os import environ
from pathlib import Path
import sys


REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'scripts/webots'))
import study


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--run', required=True, type=Path)
    p.add_argument('--route', required=True)
    p.add_argument('--seed', required=True, type=int)
    p.add_argument('--mode', required=True, choices=tuple('ABCD'))
    args = p.parse_args(argv)
    verify_display()
    run = args.run.resolve(strict=True)
    with study._lock(run):
        manifest = study._read_manifest(run)
        worker = manifest['files']['worker_manifest']
        if manifest['stand'].get('local_renderer') != 'xvfb-mesa-llvmpipe':
            raise ValueError('Not a separately named headless run')
        runtime = manifest['bindings']['headless_execution']
        for ref in runtime['file_pins']:
            if study._ref(Path(ref['path'])) != ref:
                raise ValueError('Simulator or model socket boundary changed after the freeze')
        binding = runtime['profile']
        receipt = study.read_json(Path('/execution.json'))
        if binding != receipt:
            raise ValueError('The declared immutable container runtime changed')
        expected = {'mode':args.mode, 'seed':args.seed, 'paced':False, 'worker_manifest_sha256':worker['sha256']}
        if study.read_json(Path('/bridge/ready.json')) != expected:
            raise ValueError('Model endpoint does not match the preregistered route, seed or mode')
        study._recheck(manifest)
        matches = [r for r,s,m in study._episodes(manifest) if (r['route_id'],s,m)==(args.route, args.seed, args.mode)]
        if len(matches) != 1:
            raise ValueError('Episode key not present in the frozen manifest')
        route, = matches
        root, attempts = study._try_dirs(run, route, args.seed, args.mode)
        if attempts:
            raise ValueError('The episode was already attempted; no automatic replay or overwrite')
        attempt = root/'attempt-0001'
        # Unix sockets in the Webots controller protocol have a shorter Linux path limit.
        ipc = Path('/tmp/mv-wb')
        ipc.mkdir(mode=0o700)
        environ['WEBOTS_TMPDIR'] = str(ipc)
        status = study._launch(manifest, route, args.seed, args.mode, 1, attempt)
    print(json.dumps({'scope':'webots_local_linux','mode':args.mode,'route':args.route,'seed':args.seed,'status':status}))
    return 0


def verify_display():
    if (sys.platform != 'linux' or environ.get('DISPLAY') != ':77' or environ.get('QT_QPA_PLATFORM') != 'xcb'
            or environ.get('LIBGL_ALWAYS_SOFTWARE') != '1' or environ.get('MV_OCI_MODEL') != '1'
            or not Path('/tmp/.X11-unix/X77').is_socket() or set(p.name for p in Path('/sys/class/net').iterdir()) != {'lo'}):
        raise ValueError('Expected the dedicated Linux Xvfb instance, never the desktop or a networked simulator')


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        sys.exit(f'Webots headless episode: {error}')
