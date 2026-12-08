"""Package one local snapshot with a standalone report and verifiable raw inputs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


GROUPS = ('final','qualification','timing-raw','official-plans','independent-diagnostics','reproduction')


def digest(stream):
    value=sha256()
    while part:=stream.read(1<<20):
        value.update(part)
    return value.hexdigest()


def allowed(root, group):
    for path in sorted((root/group).rglob('*')):
        name=path.relative_to(root)
        if path.is_symlink():
            raise ValueError(f'No redirects in the evidence ZIP: {name}')
        if path.is_dir() or path.name in ('.matrix.lock','.run.lock','.serial.lock','.episode.wbproj'):
            continue
        if path.suffix not in {'.json','.jsonl','.log','.csv','.txt','.md','.html','.wbt','.ini','.py','.jpg',
                               '.deflate','.zip','.yaml','.sha256'} or any(part in ('home','private-reference.json')
                                                                          for part in name.parts):
            raise ValueError(f'Not an evidence member: {name}')
        if path.stat().st_size>128*1024*1024:
            raise ValueError(f'Oversized artifact: {name}')
        yield path,name.as_posix()


def build(root, output):
    final=json.loads((root/'final/final-analysis/summary.json').read_text())
    coverage=final['coverage']
    html=root/'view/webots-headless-report.html'
    markdown=root/'view/webots-headless-summary.md'
    files=[(html,'Открыть-отчёт.html'),(markdown,'Сводка.md')]
    for group in GROUPS:
        files.extend(allowed(root,group))
    readme=f'''# Локальная серия Webots: снимок во время прогона

Откройте **Открыть-отчёт.html** в браузере или прочитайте **Сводка.md**. Снимок содержит
{coverage['with_terminal_referee_outcome']} подтверждённых эпизодов из {coverage['planned']} в отдельной Linux-матрице.
Живой прогон в архиве не меняется. Неполные результаты не подтверждают гипотезу.

- `final/` — запечатанный план Linux, снимок завершённых эпизодов и их сверенные исходы.
- `qualification/` — предварительные A/D, кадры, команды, пассивная проверка физики и весов.
- `timing-raw/` — два профиля нагрузки 20 Гц с одинаковым входом A/D, трассы и исходный workload.
- `official-plans/` — отдельный план и префлайт Bench2Drive/CARLA. Webots его не заменяет.
- `independent-diagnostics/` — предыдущие парные ветви, диагностические абляции, независимые
  оценки в виде пустых карточек и эталон OpenScene. Эти разные среды нельзя складывать с Linux-исходами.
- `reproduction/` — команды, сведения об образах и SHA-256 исходных входов; не веса.

Архив содержит сырые манифесты с локальными абсолютными путями; не используйте их как конфиг
на другой машине. После распаковки проверка: `shasum -a 256 -c SHA256SUMS`.
'''
    digests={}
    with ZipFile(output,'x',compression=ZIP_DEFLATED,compresslevel=4) as archive:
        archive.writestr('README.md',readme)
        digests['README.md']=sha256(readme.encode()).hexdigest()
        for path,name in files:
            with path.open('rb') as stream:
                digests[name]=digest(stream)
            archive.write(path,name)
        index=''.join(f'{value}  {name}\n' for name,value in sorted(digests.items()))
        archive.writestr('SHA256SUMS',index)
    with ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP CRC check failed')
        for name,value in digests.items():
            with archive.open(name) as stream:
                if digest(stream)!=value:
                    raise ValueError(f'Packaged content drifted: {name}')
    return {'size_bytes':output.stat().st_size,'members':len(digests)+1,'episodes':coverage['with_terminal_referee_outcome']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(build(args.snapshot.resolve(strict=True),args.output)))


if __name__=='__main__':
    main()
