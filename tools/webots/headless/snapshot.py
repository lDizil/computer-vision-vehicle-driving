"""Copy only finalized evidence to an immutable local reporting snapshot."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil


RECORDS = ('attempt.json','start.json','evaluator.json','referee.jsonl','trace.jsonl','worker.log','webots.log',
           'driver-status.json','timing-profile.json','images.jsonl','project/worlds/episode.wbt')


def copy(root, out, relative):
    source = root/relative
    dest = out/relative
    if source.resolve() != source or not source.is_file():
        raise ValueError(f'Expected a real evidence file: {relative}')
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,dest)


def snapshot(state, out):
    live = state/'runs/final'
    manifest_path = live/'manifest.json'
    manifest_bytes = manifest_path.read_bytes()
    digest = sha256(manifest_bytes).hexdigest()
    if json.loads((live/'manifest-integrity.json').read_text()) != {'manifest_sha256':digest}:
        raise ValueError('Live manifest differs from the original seal')
    plan=json.loads(manifest_bytes)
    if plan['stand']['local_renderer']!='xvfb-mesa-llvmpipe':
        raise ValueError('Cannot copy this non-Linux experiment')
    out.mkdir()
    for name in ('execution.json','model-preflight.json','model-preflight.log',
                 'runs/final/manifest.json','runs/final/manifest-integrity.json'):
        copy(state,out,Path(name))
    done=0
    for folder in sorted(live.glob('episodes/*/*/*/attempt-*')):
        receipt = folder/'attempt.json'
        if not receipt.is_file():
            continue
        record=json.loads(receipt.read_text())
        where=folder.relative_to(state)
        for name in RECORDS:
            evidence=folder/name
            if evidence.is_file():
                copy(state,out,where/name)
        if plan['stand'].get('driver_trace_protocol')=='terminal-journal-v1' and (folder/'driver-events.jsonl').is_file():
            copy(state,out,where/'driver-events.jsonl')
        for name,expected in record['artifacts'].items():
            if name not in RECORDS or sha256((out/where/name).read_bytes()).hexdigest()!=expected:
                raise ValueError(f'Finalized attempt was changed: {where/name}')
        index=out/where/'images.jsonl'
        if index.is_file():
            with index.open() as stream:
                for line in stream:
                    row=json.loads(line); name=Path(row['path'])
                    if len(name.parts)!=2 or name.parts[0]!='images' or name.suffix!='.jpg':
                        raise ValueError('Image path escapes its declared index')
                    copy(state,out,where/name)
                    if sha256((out/where/name).read_bytes()).hexdigest()!=row['sha256']:
                        raise ValueError(f'Published image changed: {where/name}')
        done+=1
    note={'scope':'webots_local_linux','manifest_sha256':digest,'planned':plan['planned_episodes'],
          'finalized_attempts_in_snapshot':done,'active_attempts_excluded_from_snapshot':True}
    (out/'snapshot.json').write_text(json.dumps(note,indent=2,sort_keys=True)+'\n')
    return note


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    print(json.dumps(snapshot(args.state.resolve(strict=True),args.output.resolve())))


if __name__=='__main__':
    main()
