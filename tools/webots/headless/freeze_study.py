"""Seal an A/D qualification pair or a new Linux Webots A/B/C/D matrix."""

import argparse
import json
from pathlib import Path
from shutil import rmtree
import sys
from tempfile import mkdtemp


REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'scripts/webots'))
import study


PILOT_PORT = 38125
VIRTUAL_RENDERER = 'xvfb-mesa-llvmpipe'
EXECUTION = Path('/execution.json')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--profile', required=True, choices=('qualification-ad','dev','final'))
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--inventory', required=True, type=Path)
    parser.add_argument('--timeout', type=int, default=360)
    args = parser.parse_args(argv)
    if sys.platform != 'linux' or not EXECUTION.is_file():
        raise ValueError('Freeze against the actual Linux simulator container and its execution manifest')
    receipt = study.read_json(EXECUTION)
    if (receipt.get('renderer'), receipt.get('display'), receipt.get('network')) != (VIRTUAL_RENDERER, ':77', 'none'):
        raise ValueError('Unqualified Linux or external display profile')
    run = args.run.resolve()
    if run.exists():
        raise ValueError('The preregistration directory already exists')
    config = 'dev' if args.profile == 'qualification-ad' else args.profile
    temporary = Path(mkdtemp(prefix='.freeze-', dir=run.parent))
    try:
        data = study.freeze(temporary, config, Path('/usr/local/webots/webots'), Path('/profile.json'),
                            Path('/usr/bin/python3'), args.inventory, args.timeout, Path('/protos'), port=PILOT_PORT)
        if args.profile == 'qualification-ad':
            data.update(modes=['A','D'], planned_episodes=2*len(data['routes'])*len(data['seeds']))
        data['stand']['local_renderer'] = VIRTUAL_RENDERER
        data['stand']['note'] = 'Linux Xvfb/llvmpipe; separate containers; not CARLA or continuous 1× performance'
        data['stand']['episode_purpose'] = args.profile
        data['stand']['webots_ipc_dir'] = '/tmp/mv-wb'
        data['stand']['driver_trace_protocol'] = 'terminal-journal-v1'
        root = REPO / 'tools/webots/headless'
        inputs = [root/name for name in ('lima.yaml','Dockerfile','virtual-display.sh','episode.py','freeze_study.py',
                                         'guest_study.sh','matrix.py','model_worker.py','wire_relay.py')]
        inputs.append(Path('/usr/local/webots/bin/webots-bin'))
        data['bindings']['headless_execution'] = {'profile':receipt,'file_pins':[study._ref(x) for x in inputs]}
        # The workspace is still private; publish only the final pair of files.
        (temporary/'manifest.json').unlink()
        (temporary/'manifest-integrity.json').unlink()
        study.write_json(temporary/'manifest.json', data)
        digest = study.file_sha256(temporary/'manifest.json')
        study.write_json(temporary/'manifest-integrity.json', {'manifest_sha256':digest})
        temporary.rename(run)
    finally:
        if temporary.exists():
            rmtree(temporary)
    print(json.dumps({'scope':'webots_local_linux','profile':args.profile,'planned':data['planned_episodes'],'sha256':digest}))


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f'Webots headless preregistration: {error}')
