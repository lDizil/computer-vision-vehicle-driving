"""Package admissible Webots evidence without VM state, weights or private audit references."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


SINGLE_FILES = ('MV-Webots-study.html', 'webots-model-cpu.json', 'dev-first-physical-effects.json',
                'audit-dev-actuation-selection.json', 'audit-qualification-selection.json',
                'dev-trigger-selection.json', 'final-first-A-startup-crash.json', 'final-side-A-startup-crash.json',
                'dev-d-refusal-appendix/refusal-frame-11.html', 'headless-validation/runtime.json',
                'headless-validation/render-probe.json', 'headless-validation/render-probe.log',
                'headless-validation/rig-calibration.log', 'headless-validation/lima.yaml',
                'headless-validation/vm-final-status.txt')
ATTEMPT_FILES = ('attempt.json', 'start.json', 'startup-verdict.json', 'trace.jsonl', 'worker.log', 'webots.log',
                 'referee.jsonl', 'evaluator.json', 'images.jsonl', 'driver-status.json', 'timing-profile.json',
                 'calibration.json', 'project/worlds/episode.wbt', 'fork-driver-input.json', 'fork-referee-input.json',
                 'counterfactual-receipt.json')
ANALYSIS_FOLDERS = ('final-resume-analysis', 'dev-analysis-final', 'dev-runtime', 'dev-trigger-inputs',
                    'dev-trigger-report', 'pace-dev-diagnostics', 'qualification-diagnostics')


def real_member(root, path):
    return path.is_file() and not path.is_symlink() and path.resolve() == root / path.relative_to(root)


def attempt_evidence(root, directory):
    yield from (directory / name for name in ATTEMPT_FILES if real_member(root, directory / name))
    index = directory / 'images.jsonl'
    if not real_member(root, index):
        return
    with index.open(encoding='utf-8') as stream:
        for line in stream:
            record = json.loads(line)
            relative = Path(record['path'])
            target = directory / relative
            if (len(relative.parts) != 2 or relative.parts[0] != 'images'
                    or target.suffix != '.jpg' or not real_member(root, target)
                    or sha256(target.read_bytes()).hexdigest() != record['sha256']):
                raise ValueError(f'Unverified sensor JPEG: {target}')
            yield target


def evidence(root):
    required = {root / name for name in SINGLE_FILES}
    for scope in ('dev', 'final'):
        run = root / scope
        required.update(run / name for name in ('manifest.json', 'manifest-integrity.json'))
        for directory in sorted(run.glob('episodes/*/*/*/attempt-*')):
            if not (directory / 'attempt.json').is_file():
                raise ValueError(f'Wait for or adjudicate unfinalized attempt: {directory}')
            required.update(attempt_evidence(root, directory))
    for name in ('calibration-tuned', 'contact-qualification', 'pace-dev-A', 'pace-dev-D', 'headless-validation/calibration'):
        required.update(attempt_evidence(root, root / name))
    for folder in ANALYSIS_FOLDERS:
        required.update(path for path in (root / folder).iterdir() if path.suffix in ('.csv', '.json', '.jsonl', '.md'))
    for audit in ('dev-actuation-audit', 'qualification-audit'):
        required.add(root / audit / 'audit-packet/reviewer-kit.zip')
    fork = root / 'fork-mirror-v2'
    required.update(fork / name for name in ('fork-pair.json', 'fork-plan.json', 'fork-plan-integrity.json'))
    for name in ('fast', 'alternative'):
        required.update(attempt_evidence(root, fork / name))
    for path in required:
        if not real_member(root, path):
            raise ValueError(f'Missing or redirected evidence: {path}')
    return sorted(required)


def pack(root, output):
    files = evidence(root)
    report = json.loads((root / 'final-resume-analysis/summary.json').read_text(encoding='utf-8'))
    coverage = report['coverage']
    reproducible = ('final-resume-analysis/summary.json', 'final/manifest.json', 'final/manifest-integrity.json',
                    'final-resume-analysis/attempts.csv', 'final-resume-analysis/episodes.csv')
    if not all(root / name in files for name in reproducible):
        raise ValueError('Missing primary data or frozen manifest')
    files = [root / SINGLE_FILES[0], *(path for path in files if path != root / SINGLE_FILES[0])]
    note = f'''# Webots: локальная физическая проверка прототипа MV

Откройте `MV-Webots-study.html` в браузере (интернет не нужен).
Сохранены исходы {coverage['with_terminal_referee_outcome']} из {coverage['planned']} эпизодов;
попыток {coverage['attempts']}, маршрутов с достигнутой целью {coverage['completed']}.
Это не официальный Bench2Drive/CARLA и не подтверждение гипотезы.

- `final/`, `dev/` — запечатанный план, все учтённые попытки, исходы,
  журналы Fast/Slow/Veto, показания актуаторов, физика и сохранённые JPEG.
- `final-resume-analysis/` — строка на запланированный эпизод и на попытку,
  таблицы режимов и пар, интервалы и пропуски в данных.
- `calibration-tuned/`, `contact-qualification/` — оптика и отдельный контроль контакта.
- `pace-dev-*`, `dev-runtime/` — отдельный непрерывный тест 1× и пошаговый dev.
- `headless-validation/` — независимая безоконная проверка Linux/Xvfb на том же Mac,
  с калибровкой, трассой, сохранёнными кадрами и версией программного рендера;
  не входит в матрицу модельных проездов.
- `dev-trigger-*`, `fork-mirror-v2/` — протокол триггеров и две физические ветви.
  Альтернативная ветвь не выдержала допуск трекера, пара не присваивает метку риска.
- `*/audit-packet/reviewer-kit.zip` — готовые слепые карточки и пустые формы,
  без оценок и без закрытого ключа разрешения разногласий.
- `webots-model-cpu.json`, `final/manifest.json` — настройки, версии и SHA-256 весов.
  Исходные манифесты содержат абсолютные пути стенда: для запуска на другой машине
  нужен новый манифест, а офлайн-анализ исходов не требует модели.

Проверка содержимого после распаковки: `shasum -a 256 -c SHA256SUMS`.
Код и команды находятся в `computer-vision-vehicle-driving`, `docs/webots-study.md`.
'''
    entries = {'README.md': note.encode()}
    entries.update({path.relative_to(root).as_posix(): path.read_bytes() for path in files})
    digests = {name: sha256(data).hexdigest() for name, data in entries.items()}
    index = '\n'.join(f'{digest}  {name}' for name, digest in sorted(digests.items())) + '\n'
    with ZipFile(output, 'x', compression=ZIP_DEFLATED, compresslevel=4) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
        archive.writestr('SHA256SUMS', index)
    with ZipFile(output) as archive:
        if archive.testzip() is not None or any(sha256(archive.read(name)).hexdigest() != digest
                                               for name, digest in digests.items()):
            raise ValueError('ZIP or contents checksum mismatch')
    return {'coverage': coverage, 'files': len(digests) + 1, 'bytes': output.stat().st_size,
            'sha256': sha256(output.read_bytes()).hexdigest()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--evidence', required=True, type=Path)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    print(json.dumps(pack(args.evidence.resolve(strict=True), args.output), sort_keys=True))


if __name__ == '__main__':
    main()
