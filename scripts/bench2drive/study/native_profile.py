"""Build a local manifest from the verified MV-evidence model layout (no downloads)."""

import argparse
from hashlib import file_digest
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

from native_worker_factory import ACCELERATION_SOURCES, FACTORY_PATH, PACE_PATH, WORKER_PATH, _LINUX_CUDA_DINO_PACKAGES, _MODEL_ASSETS


ADAPTERS = {'metric_observer':'metric_observer/metric_observer.py',
            'metric_preprocessing':'metric_preprocessing/dev_adapter.py',
            'native_cycle':'native_cycle/native_cycle.py','trace_runtime':'trace_runtime/trace_runtime.py'}
SOURCE_COMMIT = '4ec96edf0e7d9e80fbd75ef22e1d51a937d3a750'
PACKAGES = ('torch','torchvision','numpy','opencv-python-headless','pillow','transformers',
            'safetensors','regex','tokenizers','huggingface-hub')
PINNED_RUNTIME = ('scripts/bench2drive/study/adaptive_trigger.py','scripts/bench2drive/study/policy.py','scripts/bench2drive/carla_wire.py',
                  'scripts/bench2drive/carla_adapter.py','scripts/bench2drive/carla_steering.py',
                  'scripts/bench2drive/carla_navfix.py','scripts/bench2drive/carla_route_plan.py',
                  'scripts/bench2drive/mv_bench2drive_agent.py',
                  'src/hybrid_drive/experiments/object_time_hybrid.py','src/hybrid_drive/experiments/route_guidance.py',
                  'src/hybrid_drive/neural/scene_bridge.py','src/hybrid_drive/neural/paired_scene_risk.py',
                  'src/hybrid_drive/neural/pretrained_alignment.py','src/hybrid_drive/neural/surround_features.py',
                  'src/hybrid_drive/safety/timed_contact.py','src/hybrid_drive/safety/timed_veto.py',
                  'src/hybrid_drive/fast/forecast_proposals.py',
                  'src/hybrid_drive/experiments/curved_fast.py','src/hybrid_drive/neural/native_scene_backbones.py')


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle,'sha256').hexdigest()



def _reference(path):
    return {'path':str(path), 'sha256':digest(path)}


def profile(repo, models, revision, runtime_roots):
    adapters = models/'native-runtime/adapters'
    sparse = models/'native-runtime/sparse4d'
    detector = sparse/'official.pth'
    venv = Path(sys.executable).parent.parent.resolve()
    runtime = {'system':platform.system(),'machine':platform.machine(),'python':platform.python_version(),
               'packages':{name:importlib.metadata.version(name) for name in PACKAGES}}
    return {'schema':'mv-native-object-time-launch-v1','repository':str(repo),'repository_head':revision,
            'model_base':str(models),'sparse4d_runtime':str(sparse),'python':sys.executable,
            'python_read_roots':[str(venv), *map(str,runtime_roots)],'runtime':runtime,
            'repository_sources':{k:digest(repo/k) for k in (WORKER_PATH, FACTORY_PATH, PACE_PATH,*PINNED_RUNTIME)},
            'adapter_sources':{k:_reference(adapters/v) for k,v in ADAPTERS.items()},
            'model_assets':{k:digest(models/k) for k in _MODEL_ASSETS},
            'sparse4d_assets':{k:digest(sparse/k) for k in ('native.py','compat.py','source.json')} |
                             {'checkpoint_size':detector.stat().st_size,'checkpoint_sha256':digest(detector),
                              'source_commit':SOURCE_COMMIT},
            'reuse_adjacent_features':True,'fast_pace_target_mps':5.,'refine_braking':False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--models', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--revision', required=True)
    select = parser.add_mutually_exclusive_group()
    select.add_argument('--linux-candidate',action='store_true',help='explicit Linux-amd64 CPU path; requires bwrap')
    select.add_argument('--linux-cuda-dino',action='store_true',help='diagnostic: accelerate only DINO through Linux cu126; requires bwrap')
    select.add_argument('--mac-fast-mps',action='store_true',help='diagnostic: accelerate only DINO through Apple MPS')
    parser.add_argument('--accelerated',action='store_true',help='parallel cameras and CUDA BEV for the base worker')
    parser.add_argument('--packed-detector',action='store_true',help='enable acceleration including packed Sparse4D')
    parser.add_argument('--python-read-root', action='append', type=Path, default=[])
    args = parser.parse_args(argv)
    if sys.prefix == sys.base_prefix:
        parser.error('Use the isolated model virtual environment')
    row = profile(args.repo.resolve(strict=True),args.models.resolve(strict=True),args.revision,
                  [p.resolve(strict=True) for p in args.python_read_root])
    if args.linux_candidate or args.linux_cuda_dino:
        row['linux_candidate'] = True
    if args.linux_cuda_dino:
        runtime = row['runtime']
        if ((runtime['system'], runtime['machine']) not in {('Linux','x86_64'), ('Linux','amd64')}
                or any(runtime['packages'].get(name) != expected
                       for name, expected in _LINUX_CUDA_DINO_PACKAGES.items())):
            parser.error('CUDA DINO diagnostics require the isolated Linux amd64 cu126 package profile')
        row['linux_cuda_dino'] = True
    if args.mac_fast_mps:
        row['mac_fast_component_mps'] = True
    if args.accelerated or args.packed_detector:
        if not (args.linux_cuda_dino or args.mac_fast_mps):
            parser.error('Acceleration requires an explicit GPU profile')
        row['accelerated'] = True
        row['packed_detector'] = args.packed_detector
        row['repository_sources'].update({k:digest(args.repo/k) for k in ACCELERATION_SOURCES})
        if args.packed_detector and args.linux_cuda_dino:
            row['runtime']['packages']['cupy-cuda12x'] = importlib.metadata.version('cupy-cuda12x')
    with args.output.open('x',encoding='utf-8') as file:
        json.dump(row,file,indent=2,sort_keys=True,allow_nan=False)
        file.write('\n')


if __name__ == '__main__':
    main()
