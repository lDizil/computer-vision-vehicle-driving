"""Read a sealed report/archive without asking the simulator to open a display."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile


def verify(path):
    with ZipFile(path) as archive:
        names=set(archive.namelist())
        data=json.loads(archive.read('final/final-analysis/summary.json'))
        sealed=json.loads(archive.read('final/runs/final/manifest-integrity.json'))
        manifest=archive.read('final/runs/final/manifest.json')
        if data['manifest_sha256'] != sealed['manifest_sha256'] or sha256(manifest).hexdigest()!=sealed['manifest_sha256']:
            raise ValueError('Snapshot does not use the sealed matrix')
        if len(archive.namelist())!=len(names) or archive.testzip() is not None:
            raise ValueError('Duplicate filenames or bad ZIP member')
        check={}
        for entry in archive.read('SHA256SUMS').decode().splitlines():
            value, sep, name=entry.partition('  ')
            if not sep or name in check:
                raise ValueError('Invalid packaged checksum index')
            check[name]=value
        if set(check)!=names-{'SHA256SUMS'}:
            raise ValueError('Unlisted member in results ZIP')
        for name, value in check.items():
            if Path(name).is_absolute() or '..' in Path(name).parts or sha256(archive.read(name)).hexdigest()!=value:
                raise ValueError(f'Bad artifact name or digest: {name}')
    c=data['coverage']; expected=c['planned']; actual=c['with_terminal_referee_outcome']
    return {'scope':'webots_local_linux','manifest_sha256':sealed['manifest_sha256'],'episodes':actual,'planned':expected,
            'archive_sha256':sha256(path.read_bytes()).hexdigest(),'complete_local_matrix':actual==expected}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    args=p.parse_args()
    print(json.dumps(verify(args.archive),sort_keys=True))


if __name__=='__main__':
    main()
