"""Reproduce the CPU-only synthetic Fast head experiment in a fresh local directory."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


_FILES=('capture.py','common.py','dataset.py','evaluate.py','fit.py','predict.py','protocol.json',
        'sensor_io.py','stage.py')
_SEQUENCE=(('stage.py','train'),('stage.py','dev'),('capture.py','train'),('capture.py','dev'),
           ('fit.py',),('predict.py','dev'),('evaluate.py','dev'),
           ('stage.py','test'),('capture.py','test'),('predict.py','test'),('evaluate.py','test'))


def run(work, native_profile):
    repo=Path(__file__).resolve().parents[2]
    scripts=repo/'scripts/bench2drive'
    source=scripts/'synthetic_fast_recipe'
    work=work.resolve()
    if work==repo or repo in work.parents:
        raise ValueError('Put generated observations and checkpoints outside the repository')
    native_profile=native_profile.resolve(strict=True)
    if not native_profile.is_file():
        raise ValueError('Pass the trusted local native profile file')
    work.mkdir(mode=0o700,parents=False,exist_ok=False)
    for name in _FILES:
        shutil.copyfile(source/name,work/name)
    home,tmp,cache=(work/'runtime'/part for part in ('home','tmp','cache'))
    for path in (home,tmp,cache):
        path.mkdir(mode=0o700,parents=True)
    env={'PATH':os.defpath,'LC_ALL':'C'}
    env.update(MV_FAST_NATIVE_PROFILE=str(native_profile),
               PYTHONPATH=os.pathsep.join(map(str,(work,repo/'src',scripts))),
               HOME=str(home),TMPDIR=str(tmp),XDG_CACHE_HOME=str(cache),
               PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
               TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
               OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='4')
    for stage,*args in _SEQUENCE:
        subprocess.run([sys.executable,'-B','-u',str(work/stage),*args],cwd=work,env=env,check=True)
    print(f'Frozen training and evaluation: {work}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir',type=Path,required=True,help='a new directory outside the checkout')
    parser.add_argument('--native-profile',type=Path,required=True,help='already installed, trusted local assets')
    args=parser.parse_args()
    run(args.work_dir,args.native_profile)


if __name__=='__main__':
    main()
