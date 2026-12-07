"""Render standalone Russian Markdown/HTML from local Linux Webots evidence.

This program reads JSON/CSV and hashes files. It does not launch a simulator,
infer missing outcomes, reuse a Darwin run as Linux evidence, or attach logs,
frame bytes, identifiers from local paths, or model weights to the reports.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import csv
import hashlib
from html import escape
import json
from math import isclose, isfinite
from pathlib import Path
import re


_ROLES = ('qualification-ad', 'final')
_MODES = {'A': 'Fast', 'B': 'Fast + геометрия', 'C': 'Fast + Slow без Veto', 'D': 'Fast + Slow + Veto'}
_PAIRS = {'D-A': 'полная связка против Fast', 'B-A': 'геометрия отдельно', 'C-A': 'Slow без дополнительного Veto',
          'D-C': 'дополнительная проверка совета', 'D-B': 'добавление Slow к геометрической проверке'}
_ENDPOINTS = {'contact': 'Контакт', 'success': 'Успех'}
_STATES = ('completed', 'agent_failure', 'technical_failure', 'incomplete', 'invalid', 'missing')
_STATUSES = {'completed': 'цель достигнута', 'agent_failure': 'неуспех агента', 'technical_failure': 'технический отказ',
             'incomplete': 'незавершён', 'invalid': 'данные некорректны', 'missing': 'отсутствует'}
_OUTCOMES = {'goal': 'цель достигнута', 'contact': 'контакт', 'collision': 'контакт', 'timeout': 'дедлайн',
             'off_road': 'выезд из коридора', 'stalled': 'застревание', 'control_refusal': 'отказ управления'}
_DECISIONS = {'undetermined': 'неопределён', 'met': 'достигнут локально', 'not_met': 'не достигнут локально',
              'not_qualified': 'нет квалифицированного замера', 'not_1x': 'профиль не подтвердил 1×',
              'insufficient_data': 'недостаточно данных', 'met_locally': 'достигнуто локально',
              'not_met_locally': 'не достигнуто локально', 'not_applicable': 'не применяется'}
_BLOCKERS = {'paired_episode_missing': 'часть пар ещё не завершена',
             'causal_prefix_not_established': 'не подтверждён общий префикс управления',
             'no_paired_terminal_episodes': 'нет пар с двумя подтверждёнными исходами',
             'not_holdout_profile': 'это квалификация переноса, не независимая выборка',
             'scenario_cluster_bootstrap_not_available': 'недостаточно сценариев для интервала',
             'capture_wall_clock_outside_bound': 'подача вышла за допуск по монотонным часам',
             'nominal_schedule_mismatch': 'границы запуска не совпали с расписанием',
             'capture_schedule_outside_prespecified_jitter': 'подача вышла за допуск по монотонным часам',
             'no_sensor_delivery_evidence': 'нет подтверждённой доставки сенсоров'}
_TIMING = [('p95 задержки Slow', 'slow_received_inference_p95_ms', 'slow_latency_p95', 300., 'мс'),
           ('Доля запусков Slow по всем входным кадрам', 'slow_launch_fraction', 'slow_launch_fraction', 15., '%'),
           ('p95 интервала новых команд Fast', 'new_fast_interval_p95_ms', 'new_fast_command_interval_p95', 100., 'мс')]
_SAFE_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.:+-]{0,299}\Z')
_SHA = re.compile(r'[0-9a-f]{64}\Z')
_IMAGE_SHA = re.compile(r'sha256:[0-9a-f]{64}\Z')


def _digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(data)
    return result.hexdigest()


def _checked_hash(value, name='SHA-256'):
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise ValueError(f'Некорректный {name}')
    return value


def _inside(path, parent, *, relative=True):
    resolved = path.resolve(strict=True)
    if resolved != path or (relative and not resolved.is_relative_to(parent)) or not resolved.is_file():
        raise ValueError(f'Источник должен быть обычным файлом: {path.name}')
    return resolved


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f'Повтор JSON-поля: {key}')
        result[key] = value
    return result


def _bad_constant(value):
    raise ValueError(f'Недопустимое число JSON: {value}')


def _unsigned(value, name):
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and re.fullmatch(r'0|[1-9][0-9]{0,15}', value):
        return int(value)
    raise ValueError(f'Ожидалось целое неотрицательное: {name}')


def _finite(value, name):
    if value is None or value == '':
        return None
    if type(value) not in (int, float, str):
        raise ValueError(f'Некорректное число: {name}')
    f = float(value)
    if not isfinite(f):
        raise ValueError(f'Неконечное число: {name}')
    return f


def _flag(value, field):
    if value in ('', None):
        return None
    if value is True or value == 'True':
        return True
    if value is False or value == 'False':
        return False
    raise ValueError(f'Некорректный флаг: {field}')


def _identifier(value, name):
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise ValueError(f'Некорректный идентификатор: {name}')
    return value


def _keymap(rows, key):
    result = {}
    for row in rows:
        identity = key(row)
        if identity in result:
            raise ValueError('Повтор записи с одним ключом маршрута или сравнения')
        result[identity] = row
    return result


class Evidence:
    def __init__(self, root):
        self.root = root.resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError('Корень доказательств должен быть каталогом')
        self.sources = {}
        self.pins = self._manifest_hashes()

    def _manifest_hashes(self):
        checksum_list = self.root / 'SHA256SUMS'
        if not checksum_list.is_file():
            return {}
        pins = {}
        for line in _inside(checksum_list, self.root).read_text(encoding='utf-8').splitlines():
            if not line:
                continue
            digest, separator, name = line.partition('  ')
            item = Path(name)
            if not separator or item.is_absolute() or '..' in item.parts or name in pins or not name:
                raise ValueError('Некорректный индекс SHA256SUMS')
            pins[name] = _checked_hash(digest)
        return pins

    def path(self, rel, required=False):
        name = Path(rel)
        if name.is_absolute() or '..' in name.parts:
            raise ValueError('Внутренний источник вне каталога доказательств')
        path = self.root / name
        if not path.exists() and not path.is_symlink():
            if required:
                raise ValueError(f'Нет файла {name.name}')
            return None
        return _inside(path, self.root)

    def read(self, rel, *, required=False):
        path = self.path(rel, required)
        if path is None:
            return None
        if path.stat().st_size > 32 * 1024 * 1024:
            raise ValueError(f'Файл слишком велик для отчёта: {path.name}')
        name = Path(rel).as_posix()
        digest = self.sources[name] = _digest(path)
        if name in self.pins and self.pins[name] != digest:
            raise ValueError(f'Сумма файла не совпала с SHA256SUMS: {path.name}')
        return path.read_text(encoding='utf-8')

    def doc(self, rel, *, required=False):
        data = self.read(rel, required=required)
        if data is None:
            return None
        output = json.loads(data, object_pairs_hook=_unique, parse_constant=_bad_constant)
        if not isinstance(output, dict):
            raise ValueError(f'Ожидался JSON-объект: {Path(rel).name}')
        return output

    def csv(self, rel, required_headers):
        content = self.read(rel, required=True)
        reader = csv.DictReader(content.splitlines())
        names = reader.fieldnames or []
        if not set(required_headers) <= set(names) or len(names) != len(set(names)):
            raise ValueError(f'Некорректные поля CSV: {Path(rel).name}')
        values = list(reader)
        if any(None in row or None in row.values() for row in values):
            raise ValueError(f'Неполная строка CSV: {Path(rel).name}')
        return values


@dataclass
class Analysis:
    role: str
    manifest: dict | None = None
    summary: dict | None = None
    episodes: tuple = ()
    modes: tuple = ()
    pairs: tuple = ()
    raw_qualifications: tuple = ()
    transfer: dict | None = None
    verified: bool = False
    reason: str = 'манифест и таблицы пока отсутствуют'


def load_analysis(evidence, role, execution, preflight):
    ref = f'runs/{role}'
    manifest = evidence.doc(f'{ref}/manifest.json')
    summary = evidence.doc(f'{role}-analysis/summary.json')
    analysis = Analysis(role, manifest=manifest)
    if manifest is not None:
        _verify_manifest(evidence, ref, role, manifest, execution, preflight)
        analysis.reason = 'манифест проверен; результаты анализатора пока отсутствуют'
    if summary is None:
        return analysis
    if manifest is None:
        analysis.reason = 'таблица есть, но нет закреплённого манифеста для проверки'
        return analysis
    _verify_summary(evidence, ref, role, manifest, summary)
    if execution is None or preflight is None:
        analysis.reason = 'исходы не показаны: отсутствуют execution или аттестация загрузки модели'
        return analysis
    data = f'{role}-analysis'
    episodes = evidence.csv(f'{data}/episodes.csv', ('route_id', 'scenario', 'seed', 'mode', 'status', 'tuning',
                                                     'conflict_slice', 'contact', 'success'))
    modes = evidence.csv(f'{data}/mode-metrics.csv', ('mode', 'seed', 'scenario_seed_episodes_planned',
                                                    'episodes_with_referee_outcome', 'with_contact', 'successful'))
    pairs = evidence.csv(f'{data}/pairs.csv', ('route_id', 'seed', 'comparison', 'base_mode', 'alternative_mode',
                                              'base_status', 'alternative_status', 'contact_transition', 'success_transition',
                                              'base_contact', 'alternative_contact', 'base_success', 'alternative_success',
                                              'prefix_status', 'first_differing_frame', 'known_applied_commands_differ'))
    _check_tables(manifest, summary, episodes, modes, pairs)
    analysis.summary, analysis.episodes, analysis.modes, analysis.pairs = summary, tuple(episodes), tuple(modes), tuple(pairs)
    if role == 'qualification-ad':
        analysis.raw_qualifications = tuple(_qualification_receipts(evidence, ref, episodes, preflight))
        analysis.transfer = _transfer(evidence, ref, analysis)
    analysis.verified, analysis.reason = True, 'SHA-256 манифеста, привязка стенда/модели и таблицы сопоставлены'
    return analysis


def _verify_manifest(evidence, ref, role, manifest, execution, preflight):
    pin = evidence.doc(f'{ref}/manifest-integrity.json', required=True)
    digest = evidence.sources[f'{ref}/manifest.json']
    if _checked_hash(pin.get('manifest_sha256')) != digest:
        raise ValueError(f'{role}: контрольная сумма манифеста не совпала')
    stand = manifest.get('stand', {})
    if (manifest.get('scope') != 'webots_local' or stand.get('system') != 'Linux'
            or stand.get('local_renderer') != 'xvfb-mesa-llvmpipe' or stand.get('episode_purpose') != role
            or stand.get('time_profile') != 'lockstep_step_owned'):
        raise ValueError(f'{role}: манифест не принадлежит новой Linux/Webots серии')
    expect_profile = 'dev' if role == 'qualification-ad' else 'final'
    if manifest.get('profile') != expect_profile:
        raise ValueError(f'{role}: назначение манифеста не соответствует выборке')
    bound_modes = ['A', 'D'] if role == 'qualification-ad' else list(_MODES)
    actual_modes = manifest.get('modes')
    if not isinstance(actual_modes, list) or set(actual_modes) != set(bound_modes) or len(actual_modes) != len(bound_modes):
        raise ValueError(f'{role}: разные экспериментальные режимы')
    if execution is not None and manifest.get('bindings', {}).get('headless_execution', {}).get('profile') != execution:
        raise ValueError(f'{role}: анализ и данное окружение не относятся к одному стенду')
    worker = (manifest.get('files', {}).get('worker_manifest') or {}).get('sha256')
    if preflight is not None and _checked_hash(worker, 'профиля модели') != preflight.get('launch_manifest_sha256'):
        raise ValueError(f'{role}: модель в манифесте не совпала с моделью в аттестации')


def _verify_summary(evidence, ref, role, manifest, summary):
    if (summary.get('schema_version') != 1 or summary.get('scope') != 'webots_local'
            or summary.get('profile') != manifest['profile'] or summary.get('stand') != manifest['stand']
            or summary.get('manifest_sha256') != evidence.sources[f'{ref}/manifest.json']
            or summary.get('planned_seeds') != manifest['seeds']):
        raise ValueError(f'{role}: вывод анализатора не привязан к манифесту')


def _check_tables(manifest, summary, episodes, modes, pairs):
    routes = _keymap(manifest['routes'], lambda r: _identifier(r['route_id'], 'route_id'))
    seeds = [_unsigned(s, 'seed') for s in manifest['seeds']]
    arms = manifest['modes']
    expected = {(route, seed, mode) for route in routes for seed in seeds for mode in arms}
    by_episode = _keymap(episodes, lambda e: (e['route_id'], _unsigned(e['seed'], 'seed'), e['mode']))
    if len(seeds) != len(set(seeds)) or set(by_episode) != expected or len(expected) != manifest['planned_episodes']:
        raise ValueError('Таблица эпизодов не соответствует полной матрице манифеста')
    states = Counter(e['status'] for e in episodes)
    if set(states) - set(_STATES):
        raise ValueError('В таблице эпизодов неизвестный статус')
    for e in episodes:
        route = routes[e['route_id']]
        if any(_flag(e[k], k) != route[k] for k in ('tuning', 'conflict_slice')) or e['scenario'] != route['scenario']:
            raise ValueError('Эпизод вышел из назначенного сценария или независимой выборки')
        terminal = e['status'] in ('completed', 'agent_failure')
        verdict = [_flag(e[k], k) for k in ('contact', 'success')]
        if terminal != all(v is not None for v in verdict) or (not terminal and any(v is not None for v in verdict)):
            raise ValueError('Контакт/успех размечен вне подтверждённого исхода')
        if terminal and (verdict[1] != (e['status'] == 'completed') or verdict == [True, True]):
            raise ValueError('Контакт, цель и статус эпизода противоречат друг другу')
    coverage = summary['coverage']
    if (coverage['planned'] != len(episodes) or any(coverage[s] != states[s] for s in _STATES)
            or coverage['with_terminal_referee_outcome'] != states['completed'] + states['agent_failure']):
        raise ValueError('Счётчики покрытия не сходятся с таблицей эпизодов')
    _check_mode_totals(arms, seeds, episodes, modes, summary)
    _check_pair_totals(routes, seeds, arms, by_episode, pairs, summary)


def _check_mode_totals(arms, seeds, episodes, modes, summary):
    groups = _keymap(modes, lambda r: (r['mode'], _unsigned(r['seed'], 'seed') if r['seed'] else None))
    internal = _keymap(summary['mode_metrics'], lambda r: (r['mode'], r['seed']))
    expected = {(m, seed) for m in arms for seed in [None, *seeds]}
    if set(groups) != expected or set(internal) != expected:
        raise ValueError('Агрегаты не покрывают ожидаемые режимы и seed')
    for (mode, seed), count in groups.items():
        cohort = [e for e in episodes if e['mode'] == mode and (seed is None or int(e['seed']) == seed)]
        terminals = [e for e in cohort if e['status'] in ('agent_failure', 'completed')]
        expected_counts = dict(scenario_seed_episodes_planned=len(cohort), episodes_with_referee_outcome=len(terminals),
                               with_contact=sum(_flag(e['contact'], 'contact') is True for e in terminals),
                               successful=sum(_flag(e['success'], 'success') is True for e in terminals))
        for key, n in expected_counts.items():
            if _unsigned(count[key], key) != n or internal[(mode, seed)].get(key) != n:
                raise ValueError('Результаты по режимам не совпали с таблицей эпизодов')


def _check_pair_totals(routes, seeds, arms, episodes, pairs, summary):
    comparisons = [c for c in _PAIRS if set(c.split('-')) <= set(arms)]
    by_pair = _keymap(pairs, lambda r: (r['route_id'], _unsigned(r['seed'], 'seed'), r['comparison']))
    if set(by_pair) != {(r, seed, c) for r in routes for seed in seeds for c in comparisons}:
        raise ValueError('Сравнения не покрывают закреплённые пары')
    for (route, seed, name), row in by_pair.items():
        alt, base = name.split('-')
        if (row['base_mode'], row['alternative_mode']) != (base, alt):
            raise ValueError('Порядок режимов в паре отличается от протокола')
        for field in ('tuning','conflict_slice'):
            if field in row and _flag(row[field],field) != routes[route][field]:
                raise ValueError('Пара ошибочно отнесена к другому срезу')
        for how, e in (('base', episodes[route,seed,base]), ('alternative', episodes[route,seed,alt])):
            if row[f'{how}_status'] != e['status'] or any(row[f'{how}_{k}'] != e[k] for k in _ENDPOINTS):
                raise ValueError('Исход парного сравнения не совпал с эпизодом')
        for end, favourable in (('contact', False), ('success', True)):
            x, y = (_flag(row[f'{s}_{end}'], end) for s in ('base', 'alternative'))
            if x is None or y is None:
                want = 'outcome_unavailable'
            elif x == y:
                changed = _flag(row['known_applied_commands_differ'], 'control change')
                want = 'outcome_unchanged_control_' + {None:'unknown', False:'unchanged', True:'changed'}[changed]
            else:
                want = 'improved' if y == favourable else 'worsened'
            if row[f'{end}_transition'] != want:
                raise ValueError('Подмена классификации перехода в паре')
    estimates = _keymap(summary['paired'], lambda r: (r['comparison'], r['endpoint']))
    expected_estimates = {(c,k) for c in comparisons for k in _ENDPOINTS} if set(arms) == set(_MODES) else set()
    if set(estimates) != expected_estimates:
        raise ValueError('Неполные парные оценки в сводке')
    for (name, end), est in estimates.items():
        planned = [r for (route,_seed,comparison),r in by_pair.items() if comparison == name and not routes[route]['tuning']
                   and (end == 'success' or routes[route]['conflict_slice'])]
        # DEV/qualification estimates are diagnostic summaries of its own tuned routes.
        if summary['profile'] != 'final':
            planned = [r for (route,_seed,comparison),r in by_pair.items() if comparison == name
                       and (end == 'success' or routes[route]['conflict_slice'])]
        matched = [r for r in planned if r[f'{end}_transition'] != 'outcome_unavailable']
        vals = [sum(_flag(r[f'{side}_{end}'], end) is True for r in matched) for side in ('base', 'alternative')]
        expected = dict(planned_pairs=len(planned), matched_pairs=len(matched), base_events=vals[0], alternative_events=vals[1],
                        verified_prefixes=sum(r['prefix_status'] == 'verified' for r in matched),
                        pairs_better_base=sum(r[f'{end}_transition'] == 'worsened' for r in matched),
                        pairs_better_alternative=sum(r[f'{end}_transition'] == 'improved' for r in matched))
        if any(est.get(key, 0) != n for key,n in expected.items()):
            raise ValueError('Парные оценки не соответствуют исходам и покрытию')
        delta = (vals[1] - vals[0]) * 100. / len(matched) if matched else None
        actual = _finite(est.get('difference_pp'), 'difference_pp')
        if (actual is None) != (delta is None) or (actual is not None and not isclose(actual, delta, abs_tol=1e-8)):
            raise ValueError('Разность долей не совпала с исходными числителями')


def _qualification_receipts(evidence, ref, episodes, preflight):
    """Optionally recompute six-camera/input and next-sensor evidence from raw pins."""
    cameras = {'CAM_F0','CAM_L0','CAM_R0','CAM_L2','CAM_R2','CAM_B0'}
    for row in episodes:
        if row['status'] not in ('agent_failure','completed') or not row.get('path'):
            continue
        rel = Path(ref) / row['path']
        expected = Path(ref) / 'episodes' / row['route_id'] / row['seed'] / row['mode']
        if rel.parent != expected or not re.fullmatch(r'attempt-[0-9]{4}', rel.name):
            raise ValueError('Ссылка на опыт квалификации не совпала с его ключом')
        attempt = evidence.doc(rel/'attempt.json')
        if attempt is None:
            continue
        if (attempt.get('seed') != int(row['seed']) or attempt.get('mode') != row['mode']
                or attempt.get('route_id') != row['route_id'] or attempt.get('status') != row['status']):
            raise ValueError('Исход квалификации не привязан к своей попытке')
        artifacts = attempt.get('artifacts',{})
        manifest_pin = preflight['launch_manifest_sha256']
        raw = {}
        for name in ('trace.jsonl','evaluator.json','worker.log'):
            key = rel/name
            data = evidence.read(key)
            if data is None or artifacts.get(name) is None:
                break
            if _checked_hash(artifacts[name]) != evidence.sources[key.as_posix()]:
                raise ValueError('Сырая квитанция квалификации изменилась после прогона')
            raw[name]=data
        if len(raw) != 3:
            continue
        loaded = [json.loads(v.split(' ',1)[1]) for v in raw['worker.log'].splitlines() if v.startswith('MV_LOADED_MODEL ')]
        bound_model = (len(loaded) == 1 and loaded[0].get('launch_manifest_sha256') == manifest_pin
                       and loaded[0].get('verified_model_assets') == preflight['verified_model_assets'])
        trace = [json.loads(v) for v in raw['trace.jsonl'].splitlines()]
        eval_result = json.loads(raw['evaluator.json'])
        if len(trace) != _unsigned(row['referee_frames'],'referee frames') or eval_result.get('frame_count') != len(trace):
            raise ValueError('Длина сырых трасс квалификации не совпала с таблицей')
        consecutive = longest = applied = joined = 0
        previous = -1
        for tick in trace:
            frame = _unsigned(tick['frame_id'],'frame')
            hashes = tick.get('camera_sha256',{})
            complete = tick.get('sensor_count') == 9 and set(hashes)==cameras and all(_SHA.fullmatch(x) for x in hashes.values())
            consecutive = consecutive + 1 if complete and frame == previous+1 else int(complete)
            longest = max(longest,consecutive)
            previous = frame
            joined += tick.get('wire_sha256') is not None
            next_tick=tick.get('next_sensor') or {}
            applied += tick.get('command_applied') is True and next_tick.get('frame_id') == frame+1
        yield (row['mode'], len(trace), longest, joined, applied, 'да' if bound_model else 'нет')


def _transfer(evidence, ref, analysis):
    report = evidence.doc('transfer-check.json')
    if report is None:
        return None
    if (report.get('scope') != 'webots_local_linux' or report.get('manifest_sha256') != evidence.sources[f'{ref}/manifest.json']
            or report.get('pair') not in analysis.pairs or set(report.get('arms',{})) != {'A','D'}):
        raise ValueError('Квитанция переноса не привязана к манифесту и паре Linux A/D')
    for mode, own in report['arms'].items():
        source = next((e for e in analysis.episodes if e['mode'] == mode),None)
        raw = next((v for v in analysis.raw_qualifications if v[0] == mode),None)
        if source is None or any(_unsigned(own[field],field) > _unsigned(source[key],key) for field,key in (
                ('consecutive_sensor_packets','referee_frames'),('wire_joined_with_fast','worker_joined_ticks'),
                ('applied_plans_with_motion','new_plan_ticks'),('slow_completion_records','slow_launches'))):
            raise ValueError('Квитанция переноса противоречит счётчикам эпизодов')
        if raw is not None and (own['consecutive_sensor_packets']!=raw[2] or own['applied_plans_with_motion']>raw[4]):
            raise ValueError('Квитанция переноса противоречит сырой трассе')
    return report


def load_execution(evidence):
    value = evidence.doc('execution.json')
    if value is None:
        return None
    keys = ('scope', 'renderer', 'display', 'network', 'execution_architecture', 'source_revision', 'renderer_provenance',
            'renderer_image_id', 'model_image_id', 'guest_machine', 'guest_kernel', 'cpu_limits', 'memory_limits_gib')
    if not set(keys) <= value.keys() or (value['scope'],value['renderer'],value['display'],value['network'],
            value['execution_architecture']) != ('webots_local_linux','xvfb-mesa-llvmpipe',':77','none','linux/amd64'):
        raise ValueError('execution.json не подтверждает независимый headless профиль Linux/Webots')
    if not re.fullmatch(r'[0-9a-f]{7,64}', value['source_revision']):
        raise ValueError('Некорректная закреплённая ревизия Linux стенда')
    for k in ('renderer_image_id','model_image_id'):
        if not isinstance(value[k],str) or not _IMAGE_SHA.fullmatch(value[k]):
            raise ValueError('Нужны content ID образов Linux')
    if not isinstance(value['renderer_provenance'],str) or not value['renderer_provenance'].startswith('llvmpipe'):
        raise ValueError('Нет аппаратно независимой аттестации Mesa llvmpipe')
    for key in ('cpu_limits','memory_limits_gib'):
        for component in ('renderer','model'):
            if not _unsigned(value[key][component],f'{component} resource cap'):
                raise ValueError('Не закреплены ограничения ресурсов компонентов')
    return value


def load_model(evidence, execution):
    value = evidence.doc('model-preflight.json')
    if value is None:
        return None
    runtime = value.get('runtime', {})
    if (value.get('schema') != 'mv-native-object-time-preflight-v1'
            or value.get('status') != 'worker_factory_loaded' or value.get('inference_run') is not False
            or runtime.get('system') != 'Linux' or runtime.get('machine') not in ('x86_64','amd64')
            or runtime.get('linux_candidate') is not True or runtime.get('model_device') != 'cpu'
            or value.get('mac_fast_component_mps') is not False):
        raise ValueError('model-preflight.json не подтверждает загрузку Linux CPU без подмены модели')
    devices = runtime.get('model_devices') or {}
    six = {'bridge','dino','geometry_boxes','geometry_road','independent_detector','pythia'}
    if set(devices) != six or any(v != 'cpu' for v in devices.values()):
        raise ValueError('Аттестация не покрывает все компоненты модели')
    note = value.get('repository_head_note','')
    if execution is not None and (not isinstance(note,str) or note.split('+',1)[0] != execution['source_revision']):
        raise ValueError('Аттестация загрузки от другой ревизии')
    _checked_hash(value.get('launch_manifest_sha256'), 'профиля модели')
    assets = value.get('verified_model_assets', {})
    if len(assets) < 7 or set(value.get('verified_alignment_backbones') or {}) != {'language','vision'}:
        raise ValueError('Аттестация не покрывает закреплённые веса и модели')
    for digest in assets.values():
        _checked_hash(digest)
    _checked_hash((value.get('verified_sparse4d') or {}).get('checkpoint_sha256'), 'Sparse4D')
    return value


@dataclass
class Note:
    kind: str
    data: tuple


class Report:
    def __init__(self):
        self.sections = []

    def section(self, title):
        self.sections.append((title, []))
        return self

    def text(self, value):
        self.sections[-1][1].append(Note('text', (value,)))
        return self

    def tag(self, value):
        self.sections[-1][1].append(Note('tag', (value,)))
        return self

    def table(self, headers, rows):
        values = tuple(tuple(str(cell) for cell in row) for row in rows)
        if values:
            self.sections[-1][1].append(Note('table',(tuple(headers), values)))
        return self

    def html(self, heading):
        sections = []
        for offset, (title, items) in enumerate(self.sections, 1):
            body = ''.join(_html_note(note) for note in items)
            sections.append(f'<section id="section-{offset}"><h2>{escape(title)}</h2>{body}</section>')
        nav = ''.join(f'<a href="#section-{i}">{escape(title)}</a>' for i,(title,_) in enumerate(self.sections,1))
        return ('<!doctype html>\n<html lang="ru"><head><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width,initial-scale=1">'
                f'<title>{escape(heading)}</title><style>{_CSS}</style></head><body><header><div class="layout">'
                f'<p class="kicker">ЛОКАЛЬНЫЙ ФИЗИЧЕСКИЙ ЭКСПЕРИМЕНТ</p><h1>{escape(heading)}</h1>'
                '<p>Самодостаточный отчёт · Linux / AMD64 · Webots</p></div></header>'
                f'<nav class="layout">{nav}</nav><main class="layout">{"".join(sections)}</main></body></html>\n')

    def markdown(self, heading):
        output = [f'# {heading}','']
        for title, items in self.sections:
            output.extend((f'## {title}', ''))
            for item in items:
                if item.kind == 'text':
                    output.extend((_markdown(item.data[0]),''))
                elif item.kind == 'tag':
                    output.extend((f'> {_markdown(item.data[0])}',''))
                else:
                    headers, rows = item.data
                    def line(cells):
                        return '| ' + ' | '.join(_markdown(c, table=True) for c in cells) + ' |'
                    output.extend((line(headers),line(['---']*len(headers)),*map(line, rows),''))
        return '\n'.join(output)+'\n'


def _html_note(note):
    if note.kind in ('text','tag'):
        style = '' if note.kind == 'text' else ' class="notice"'
        return f'<p{style}>{escape(note.data[0])}</p>'
    headers, values = note.data
    head = ''.join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = ''.join('<tr>'+''.join(f'<td>{escape(v)}</td>' for v in row)+'</tr>' for row in values)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _markdown(value, *, table=False):
    sanitized = re.sub(r'[\r\n\u2028\u2029]+',' ', value)
    sanitized = re.sub(r'([\\`*_\[\]<>])', r'\\\1', sanitized)
    return sanitized.replace('|',r'\|') if table else sanitized


def _fmt(number, decimals=2):
    if number is None:
        return '—'
    rendered = f'{number:.{decimals}f}'
    return (rendered.rstrip('0').rstrip('.') if '.' in rendered else rendered).replace('.',',')


def _as_percent(n, d):
    if n is None:
        return '—'
    return f'{n}/{d}' + (f' ({_fmt(n/d*100,1)}%)' if d else '')


def _interval(value):
    if value is None:
        return 'не оценён'
    lower, upper = [('-∞' if key == 'lower' else '+∞') if value.get(f'{key}_unbounded') is True
                    else _fmt(_finite(value.get(key), key)) for key in ('lower','upper')]
    return 'не оценён' if lower == upper == '—' else f'[{lower}; {upper}]'


def _coverage(analysis):
    if analysis.summary is not None:
        return analysis.summary['coverage']
    return {'planned': None if analysis.manifest is None else analysis.manifest['planned_episodes']}


def _known_rollup(analysis):
    return analysis.summary is not None


def _outcome(e):
    reason = e.get('terminal_reason')
    message = _OUTCOMES.get(reason,_STATUSES[e['status']])
    value, goal = _finite(e.get('progress_m'),'progress_m'), _finite(e.get('route_length_m'),'route_length_m')
    if value is not None and goal is not None:
        message += f', {_fmt(value)} / {_fmt(goal)} м'
    return message


def _site_report(evidence, execution, model, prior, qualifier, qualifier_platform, qualifier_model):
    # One report model feeds both formats. No CSS/scripts/media from the input
    # artifacts are copied; all displayed fields are reduced to defined values.
    by_role = {'qualification-ad':load_analysis(qualifier,'qualification-ad',qualifier_platform,qualifier_model),
               'final':load_analysis(evidence,'final',execution,model)}
    final = by_role['final']
    final_scope = _coverage(final)
    n,m = (final_scope.get(key) for key in ('with_terminal_referee_outcome','planned'))
    p = Report().section('Главное')
    if n is None:
        p.tag('Независимый итоговый вывод пока не сформирован. ' + final.reason + '.')
    else:
        suffix = 'Нельзя оценить заявленный эффект по неполной выборке.' if n < m else 'Оцениваем только локальные Webots-сцены.'
        p.tag(f'Подтверждённые исходы: {n} из {m}. {suffix}')
    p.text('В эксперименте сравниваем четыре режима на одинаковой платформе. Состояние мира и контакт измеряет отдельный '
           'оценщик. Закрытое управление по шагам и независимый тест времени — разные профили, их числа не складываем.')
    p.table(('Режим','Что меняется'),_MODES.items())
    _hardware(p, execution, model)
    _qualification(p, by_role['qualification-ad'], qualifier_platform, qualifier_model, execution, model)
    _final_tables(p, final)
    _verified_model_effects(p,evidence)
    _timing(p, evidence, execution, model)
    _supplementary(p, evidence, execution, model)
    _remaining(p, prior, evidence, qualifier)
    return p


def _verified_model_effects(report, evidence):
    value = evidence.doc('model-effect-proof/verified-effects.json')
    if value is None:
        return
    if (value.get('scope')!='webots_local_linux_verified_pairs'
            or value.get('manifest_sha256')!=_digest(evidence.path('runs/final/manifest.json',required=True))
            or any(digest!=_digest(evidence.path('final-analysis/'+name,required=True))
                   for name,digest in value['analysis_input_sha256'].items())):
        raise ValueError('Строгий расчёт пар не привязан к манифесту и исходным таблицам')
    report.section('Какие пары действительно измеряют эффект модели')
    report.text('Выше сохранены исходы симуляции. Ниже дополнительно требуем загрузку модели, полную трассу, рабочий '
                'транспорт, хотя бы один применённый план и проверенный общий префикс. Технический отказ не превращаем '
                'в эффект компонента и не удаляем его из истории физического проезда.')
    listing=[]
    for row in value['comparisons']:
        endpoint=row['endpoint']
        n,d=(_unsigned(row[k],k) for k in ('matched_pairs','planned_pairs'))
        bound=_interval(row.get('ratio_ci95' if endpoint=='contact' else 'difference_ci95_pp'))
        listing.append((row['comparison'],'контакт' if endpoint=='contact' else 'успех',f'{n}/{d}',
                        _fmt(_finite(row.get('difference_pp'),'разница')),
                        _fmt(_finite(row.get('ratio'),'отношение')) if endpoint=='contact' else '—',bound))
    report.table(('Пара','Исход','Засчитано / план','Δ, п. п.','Доли: отношение','95% ДИ: отношение или Δ'),listing)


def _hardware(report, execution, model):
    report.section('Стенд и загрузка весов')
    if execution is None:
        report.text('Не найдено описание execution.json: настройки запуска не подтверждены.')
    else:
        rev = execution['source_revision']
        cpus, ram = (execution[k] for k in ('cpu_limits','memory_limits_gib'))
        report.table(('Параметр','Факт'), [('Платформа контейнеров','Linux/AMD64'), ('Конфигурация рендера','Xvfb + Mesa llvmpipe (CPU)'),
                     ('Изоляция','Два отдельных контейнера; сеть выключена; результаты не монтируются модели'),
                     ('Лимиты рендера',f'{cpus["renderer"]} CPU / {ram["renderer"]} ГиБ'),
                     ('Лимиты модели',f'{cpus["model"]} CPU / {ram["model"]} ГиБ'),('Ревизия',rev),
                     ('Образ рендера',execution['renderer_image_id']),('Образ модели',execution['model_image_id'])])
    if model is None:
        report.text('Нет аттестации загрузки закреплённых моделей; готовность к инференсу не заявлена.')
    else:
        r = model['runtime']
        values = r.get('packages',{})
        short = ', '.join(f'{name} {_identifier(values[name], name)}' for name in ('torch','torchvision','transformers') if name in values)
        report.text('Загружены DINOv2, геометрические головы Fast, Slow Bridge/Pythia и независимый Sparse4D на CPU. '
                    'Аттестация проверяет контрольные суммы и состав, не заменяет инференс в движущейся среде.')
        report.table(('Интерпретатор','Пакеты','Профиль SHA-256'), [(_identifier(r['python'],'python'),short,
                                                                      model['launch_manifest_sha256'])])


def _qualification(report, study, platform, model, final_platform, final_model):
    report.section('Квалификация A/D — отдельно от гипотезы')
    report.text(study.reason+'; этот профиль не входит в итоговый набор.')
    if platform is not None and final_platform is not None and platform['source_revision'] != final_platform['source_revision']:
        report.text('Ревизия в квалификации: ' + platform['source_revision'] + '. Замороженная финальная серия использует другую '
                    'ревизию. Результаты переноса не подмешиваются к итоговым оценкам.')
        if model is not None and final_model is not None:
            same = (model['verified_model_assets'] == final_model['verified_model_assets']
                    and model['verified_alignment_backbones'] == final_model['verified_alignment_backbones']
                    and model['verified_sparse4d']['checkpoint_sha256'] == final_model['verified_sparse4d']['checkpoint_sha256'])
            report.text('Контрольные суммы обеих групп весов совпали.' if same else 'Контрольные суммы групп весов не совпадают.')
    if not _known_rollup(study):
        return
    c=study.summary['coverage']
    report.text(f'Есть {c["with_terminal_referee_outcome"]}/{c["planned"]} исходов. Повороты, задержка и перенос на официальные маршруты этим не доказываются.')
    report.table(('Маршрут','Seed','Режим','Терминальный исход'),
                 [(e['route_id'],e['seed'],e['mode'],_outcome(e)) for e in study.episodes])
    report.table(('Пара','Совпадение общего префикса','Первое отличие команды'),
                 [(f'{p["route_id"]}, seed {p["seed"]}: D−A',
                   'подтверждено' if p['prefix_status'] == 'verified' else 'не подтверждено',
                   f'кадр {p["first_differing_frame"]}' if p['first_differing_frame'] else 'не наблюдалось или нет данных') for p in study.pairs])
    ctable = [(r['mode'],_as_percent(int(r['slow_launches']),int(r['valid_driver_frames'])), r['slow_timeouts'],r['slow_applied_ticks'])
              for r in study.modes if not r['seed'] and all(r.get(k) for k in ('slow_launches','valid_driver_frames'))]
    if ctable:
        report.table(('Режим','Запуски Slow / такты (lockstep)','Тайм-ауты Slow','Применённые советы'), ctable)
    if study.raw_qualifications:
        report.table(('Режим','Все такты','Подряд: 6 RGB и 3 нав. входа','Привязанные модельные пакеты',
                      'Команды с подтверждением следующего такта','Совпадение загрузки весов'),study.raw_qualifications)
    else:
        report.text('В этом наборе нет всех сырых квитанций для отдельного пересчёта сенсоров и обратной связи.')
    if study.transfer is not None:
        receipt=study.transfer
        report.table(('Режим','Подряд: полные пакеты','Планы с движением + новым RGB','Запуски Slow','Записанные завершения Slow'),
            [(mode,arm['consecutive_sensor_packets'],arm['applied_plans_with_motion'],arm['slow_launches'],
              arm['slow_completion_records']) for mode,arm in receipt['arms'].items()])
        report.text(f'Общий банк Fast совпал на {int(receipt["pair"].get("matched_fast_bank_frames") or 0)} модельных кадрах. '
                    'Пошаговая аттестация не требует нового решения каждые 100 мс; этот тест не доказывает пользу Slow.')


def _final_tables(report, final):
    report.section('Независимая матрица Linux')
    manifest = final.manifest
    if manifest is not None:
        routes, seeds, arms = (manifest[k] for k in ('routes','seeds','modes'))
        report.text(f'План: {len(routes)} сценариев × {len(seeds)} seed × {len(arms)} режима = {manifest["planned_episodes"]} эпизодов. '
                    'Доля контактов D/A проверяется по заранее выделенному срезу, доля успешности — по всей независимой выборке.')
        report.table(('Сценарий','В срезе конфликтов','Выведен из независимой выборки'),
                     [(r['route_id'],'да' if r['conflict_slice'] else 'нет','да' if r['tuning'] else 'нет') for r in routes])
    if not _known_rollup(final):
        report.text(final.reason + '. Ставить нули для неисполненных прогонов нельзя.')
        _paired(report, final)
        return
    coverage = final.summary['coverage']
    report.table(('Терминальные исходы','Успешные','Неуспехи агента','Тех. отказы','Незавершённые','Некорректные','Отсутствуют','Попытки'),
        [(f'{coverage["with_terminal_referee_outcome"]}/{coverage["planned"]}',coverage['completed'],coverage['agent_failure'],
          coverage['technical_failure'],coverage['incomplete'],coverage['invalid'],coverage['missing'],coverage['attempts'])])
    metrics=[]
    for row in final.modes:
        count = int(row['episodes_with_referee_outcome'])
        plans = int(row['scenario_seed_episodes_planned'])
        contacts, successes = (int(row[k]) for k in ('with_contact','successful'))
        metrics.append((row['mode'],row['seed'] or 'все', f'{count}/{plans}',_as_percent(contacts,count),
                        _as_percent(successes,count), row.get('native_model_verified_episodes') or '—'))
    report.table(('Режим','Seed','Исходы / план','Контакт / исходы','Успех / исходы','Эпизоды с аттестацией весов'),metrics)
    report.text('Успех — достижение цели без контакта по данным оценщика. Технические отказы и отсутствующие попытки '
                'не входят в знаменатель долей по состоявшимся проездам. Контакт и дедлайн остаются неуспехами агента.')
    diagnostics = []
    for row in final.modes:
        if row['seed']:
            continue
        def qty(field):
            v=row.get(field)
            return _unsigned(v,field) if v not in (None,'') else None
        diagnostics.append((row['mode'],_as_percent(qty('protective_ticks'),qty('valid_driver_frames'))
                    if qty('valid_driver_frames') is not None else '—',qty('transport_error_ticks') if qty('transport_error_ticks') is not None else '—',
                    _as_percent(qty('slow_launches'),qty('valid_driver_frames')) if qty('valid_driver_frames') and qty('wired_ticks') == qty('worker_joined_ticks') else '—',
                    _as_percent(qty('slow_applied_ticks'),qty('slow_launches')) if qty('slow_launches') is not None else '—',
                    _as_percent(qty('veto_rejections'),qty('veto_nominations')) if qty('veto_nominations') is not None else '—'))
    report.table(('Режим','Защитные команды / такты','Ошибки транспорта (такты)','Slow / все такты','Применённые / запуски','Отказы Veto / номинации'), diagnostics)
    report.text('Эти счётчики — диагностика пошагового профиля: не заменяют измерение нагрузки 1×.')
    _paired(report, final)
    _stories(report, final)


def _paired(report, final):
    report.section('Вклад компонентов: пять парных сравнений')
    if final.summary is None:
        report.table(('Сравнение','Что отличается','Доказательство'),
                     [(k.replace('-','−'),v,'пока отсутствуют исходы') for k,v in _PAIRS.items()])
        return
    cells = []
    exclusions = []
    for estimate in final.summary['paired']:
        row = estimate
        mode = row['comparison']
        covered, total, routes, prefixes = (row[k] for k in ('matched_pairs','planned_pairs','paired_routes','verified_prefixes'))
        comparison = f'{mode.replace("-","−")} · {_PAIRS[mode]}'
        endpoint = _ENDPOINTS[row['endpoint']]
        outcome = (f'{_fmt(row["difference_pp"])} {_interval(row.get("difference_ci95_pp"))}'
                   if row.get('difference_pp') is not None else '—')
        ratio = (f'{_fmt(row["ratio"])} {_interval(row.get("ratio_ci95"))}' if row.get('ratio') is not None
                 else 'неопределено' if covered and row['endpoint']=='contact' else '—')
        transition = row.get('transitions',{})
        changed = transition.get('outcome_unchanged_control_changed',0)
        better, worse = row['pairs_better_alternative'], row['pairs_better_base']
        value = row.get('holm_adjusted_p')
        cells.append((comparison,endpoint,f'{covered}/{total} · {routes} сцен · префикс {prefixes}/{covered}',
                      _as_percent(row['base_events'],covered),_as_percent(row['alternative_events'],covered),outcome,ratio,
                      f'{better} / {worse} / {changed}',_fmt(value,3)))
        missed = row.get('excluded_by_reason',{})
        if missed:
            exclusions.append((f'{mode} · {endpoint}',sum(missed.values()),_missing_text(missed)))
    report.table(('Сравнение','Исход','Покрытие','База','Вариант','Δ п. п. [95% ДИ]','RR [95% ДИ]',
                  'Лучше / хуже / исход тот же, команда иная','p Holm'), cells)
    report.table(('Исход пары','Пропущено','Почему'),exclusions)
    report.text('Δ — доля в варианте минус доля в базе; отрицательное Δ для контактов лучше, для успеха хуже. '
                'RR — отношение частоты контакта; без базового контакта оно не определено. ДИ — парный бутстрэп '
                'по целым сценариям с их повторами; поправка Холма применяется к вторичным сравнениям.')
    for row in final.summary['paired']:
        spec = row.get('missing_pair_sensitivity', {})
        if row['comparison']=='D-A' and isinstance(spec.get('difference_range_pp'),list):
            range_pp=spec['difference_range_pp']
            if len(range_pp)==2:
                report.text(f'{_ENDPOINTS[row["endpoint"]]} D−A: при крайних исходах в пропущенных парах '
                            f'разность может лежать от {_fmt(range_pp[0])} до {_fmt(range_pp[1])} п. п.')
    crit = []
    for item in final.summary.get('criteria', []):
        name = item['criterion']
        if name not in ('local_contact_D_vs_A','local_success_D_vs_A'):
            continue
        contact = name == 'local_contact_D_vs_A'
        why = _BLOCKERS.get(item.get('reason'),'ограниченный набор локальных сценариев; не официальный вывод')
        headline = 'Верхняя граница RR контактов D/A ≤ 0,75' if contact else 'Нижняя граница Δ успеха D−A ≥ −5 п. п.'
        crit.append((headline,_fmt(item.get('estimate')),_interval(item.get('ci95')),
                     f'{item.get("paired_episodes",0)}/{item.get("planned_pairs",0)}',
                     _DECISIONS.get(item.get('status'),'неопределён'),why))
    report.table(('Критерий гипотезы','Оценка','95% ДИ','Пары','Статус','Основание'),crit)


def _missing_text(entries):
    parts=[]
    for text, count in sorted(entries.items()):
        states={}
        for token in text.split(';'):
            name,_,value=token.partition(':')
            states[name]=_STATUSES.get(value,'нет сопоставимого исхода')
        parts.append(f'{count}: база — {states.get("base","—")}, вариант — {states.get("alternative","—")}')
    return '; '.join(parts)


def _stories(report, study):
    report.section('Примеры фактических изменений')
    match = _keymap(study.episodes, lambda e: (e['route_id'],e['seed'],e['mode']))
    examples = []
    for title, kind in (('Контакта стало меньше','improved'),('Появился контакт','worsened'),
                        ('Команда изменилась, исход тот же','outcome_unchanged_control_changed'),
                        ('Вариант потерял успешный проезд','worsened'),('Вариант вернул успешный проезд','improved')):
        endpoint = 'contact' if title in ('Контакта стало меньше','Появился контакт') else 'success'
        relevant = next((p for p in study.pairs if p[f'{endpoint}_transition'] == kind and p['prefix_status']=='verified'
                         and not _flag(match[p['route_id'],p['seed'],p['base_mode']]['tuning'],'tuning')),None)
        if relevant is None:
            examples.append((title,'—','Нет подтверждённого примера в этом срезе','—'))
            continue
        key = relevant['route_id'], relevant['seed']
        base, alt = (match[key + (relevant[f'{s}_mode'],)] for s in ('base','alternative'))
        examples.append((title,f'{key[0]}, seed {key[1]} · {relevant["comparison"].replace("-","−")}',
                         f'{base["mode"]}: {_outcome(base)} → {alt["mode"]}: {_outcome(alt)}',
                         relevant['first_differing_frame'] or '—'))
    report.table(('Что видно','Сцена и сравнение','Фактические исходы','Первое отличие команды, кадр'),examples)
    report.text('Пример изменения исхода показывает пару проездов. Он не означает, что отдельный совет предотвратил '
                'конкретный контакт в зафиксированной альтернативной ветви. Для этого нужны согласованные ветви на 2,5 с.')


def _optional_evidence(evidence, folder, name, execution, model):
    receipt = evidence.doc(f'{folder}/{name}')
    if receipt is None:
        return None, 'нет артефакта'
    pin = evidence.doc(f'{folder}/provenance.json')
    if pin is None:
        if folder == 'timing' and execution is not None and model is not None and _timing_replay_bound(receipt,evidence,model):
            return receipt, 'реплей привязан к Linux образу, модели и общему входу; физика не исполнялась'
        return None, 'артефакт без привязки к этому Linux стенду; числа не засчитаны'
    if execution is None or model is None:
        return None, 'нельзя сверить стенд и модель'
    if (pin.get('scope') != 'webots_local_linux' or pin.get('execution_sha256') != evidence.sources['execution.json']
            or pin.get('model_preflight_sha256') != evidence.sources['model-preflight.json']
            or pin.get('report_sha256') != evidence.sources[f'{folder}/{name}']):
        raise ValueError(f'{folder}: цепочка происхождения артефакта не совпала')
    return receipt, 'источник привязан к Linux стенду и проверен по SHA-256'


def _timing_replay_bound(rec, evidence, model):
    arms=rec.get('arms') or []
    if rec.get('scope') != 'webots_headless_independent_sensor_workload' or len(arms) != 2 or rec.get('physical_actuator_evidence') is not False:
        return False
    official = evidence.sources['execution.json']
    profiles = [a.get('profile') or {} for a in arms]
    if [p.get('mode') for p in profiles] != ['A','D'] or profiles[0].get('workload_sha256') != profiles[1].get('workload_sha256'):
        raise ValueError('Реплей A/D не использовал один набор входов')
    for arm in profiles:
        if (arm.get('execution_environment',{}).get('execution_sha256') != official
                or arm.get('fast_model_sha256') != model['launch_manifest_sha256']
                or arm.get('real_models_verified') is not True or arm.get('independent_tick') is not True
                or arm.get('wait_for_slow') is not False):
            raise ValueError('Реплей не связан с аттестованным Linux профилем')
        _checked_hash(arm.get('trace_sha256'))
        _checked_hash(arm.get('worker_log_sha256'))
        _checked_hash(arm.get('workload_sha256'))
    return True


def _timing(report, evidence, execution, model):
    report.section('Время: отдельная непрерывная нагрузка')
    report.text('Новые команды Fast считаем между впервые применёнными планами; удержание и защитный тормоз не попадают '
                'в этот интервал. Доля Slow считается по всем входным кадрам после прогрева; p95 — по наблюдаемым '
                'ответам, дополнительно нужен знаменатель всех запусков для доли ответа за 300 мс.')
    value, status = _optional_evidence(evidence,'timing','runtime-summary.json',execution,model)
    report.tag(status.capitalize()+'. Пошаговые прогоны — не это измерение.')
    primary = {}
    if value is not None:
        arms = value.get('arms') or []
        replay = value.get('physical_actuator_evidence') is False
        if replay:
            report.text('Это подача ранее сохранённых кадров с восстановленными пикселями. В отчёте реплея '
                        'публикация команды — прокси; нет физики Webots или допуска к исполнительному устройству.')
            _replay_metrics(report,arms)
        target = next((a for a in arms if (a.get('mode') or a.get('profile',{}).get('mode')) == 'D'),None)
        native_input = value.get('a_d_timing_pairs') or []
        profile_ok = any(r.get('same_qualifying_local_load') is True for r in native_input)
        canonical_ok = value.get('qualifying_comparison') is True
        if target is not None:
            observed = target.get('timing_profile') or target.get('profile') or {}
            quantiles = target.get('timing_ms') or target.get('metrics') or {}
            stats = target.get('local_threshold_scout') or value.get('criteria', {})
            n = target.get('counts',{}).get('main_input_ticks', target.get('coverage',{}).get('expected_main_input_frames'))
            launch = target.get('slow_launches_per_all_input_ticks') or quantiles.get('slow_launched_per_input') or {}
            cadence = quantiles.get('new_fast_interval_ms',{})
            inference = quantiles.get('slow_received_inference_ms') or quantiles.get('slow_response_ms') or {}
            samples = [inference.get('samples'), n if n is not None else launch.get('denominator'), cadence.get('samples')]
            for idx, (title, first, second, limit, unit) in enumerate(_TIMING):
                item = stats.get(first) or stats.get(second) or {}
                raw = _finite(item.get('value',item.get('observed')), title)
                scaled = raw*100 if raw is not None and unit=='%' else raw
                count = samples[idx] if samples[idx] is not None else item.get('sample_count')
                if count is not None:
                    count = _unsigned(count, 'число наблюдений времени')
                no_launch = _unsigned(launch.get('numerator',0),'launches') == 0
                eligible = not replay and (profile_ok or canonical_ok) and not (no_launch and idx == 1)
                verdict = ('нет квалифицированного замера' if not eligible
                           else _DECISIONS.get(item.get('status'),'недостаточно данных'))
                primary[title] = (_fmt(scaled), count if count is not None else '—', verdict)
            guards = target.get('qualification_blockers') or observed.get('qualification_blockers',[])
            if guards:
                report.text('Ограничения такта: '+ '; '.join(_BLOCKERS.get(x,'профиль не квалифицирован') for x in guards)+'.')
            ready = target.get('usable_slow_within_300ms_per_launch') or quantiles.get('slow_usable_within_300ms_per_launch')
            if ready is not None:
                n,y = (_unsigned(ready[k],k) for k in ('numerator','denominator'))
                report.text(f'D: пригодные ответы до 300 мс — {_as_percent(n,y)} всех запусков; 0/0 — отсутствие наблюдений.')
    tab=[]
    for title,_a,_b,limit,unit in _TIMING:
        seen,n,verdict = primary.get(title,('—','—','не измерено'))
        tab.append((title,f'≤ {_fmt(limit)} {unit}',seen,n,verdict))
    report.table(('Порог','Требование','Наблюдение D','Отсчёты / входные кадры','Статус'),tab)


def _replay_metrics(report,arms):
    rows=[]
    for arm in arms:
        proxy = arm.get('proxy_only') or {}
        if not proxy:
            continue
        ready = proxy.get('fast_banks_ready')
        if ready is None:
            continue
        n = _unsigned(proxy['nominal_input_frames'],'repay input frames')
        snapshot = arm.get('profile',{})
        coverage=arm.get('coverage',{})
        requirements=proxy.get('worker_completed_within_300ms_per_launch',{})
        attempts=_unsigned(requirements.get('denominator',0),'Slow launches')
        done=_unsigned(requirements.get('numerator',0),'Slow fast completions')
        rows.append((snapshot.get('mode','—'), n, snapshot.get('warmup_frames','—'),
            _as_percent(_unsigned(proxy['worker_received_frames'],'доставлено'),n),ready,
            proxy.get('observed_late_replies','—'),proxy.get('new_fast_proxy_publications','—'),
            _as_percent(done,attempts),proxy.get('launches_with_missing_completion_time','—'),
            _fmt(_finite(coverage.get('max_abs_capture_jitter_ms'),'реплей джиттер'),2)))
    report.table(('Режим','Основные входы','Прогрев','Принято моделью / входы','Готовые планы Fast','Опоздавшие планы',
                  'Новые прокси-команды','Завершения Slow ≤ 300 мс / запуски','Без отметки завершения','Макс. джиттер, мс'),rows)


def _supplementary(report, evidence, execution, model):
    report.section('Триггеры, парные ветви и независимое чтение объяснений')
    trigger,state1 = _optional_evidence(evidence,'trigger','trigger-report.json',execution,model)
    report.text(f'Триггер: {state1}. Метку риска получаем от контрольной ветви, не из результата обычного заезда.')
    if trigger is not None:
        total = _unsigned(trigger.get('planned_windows',0),'trigger windows')
        methods = []
        for key,title in (('contact','прогноз контакта'),('contact_or_occlusion','контакт или закрытие обзора'),('periodic','периодический вызов')):
            v = trigger.get('methods',{}).get(key)
            if v is None:
                continue
            n = _unsigned(v.get('label_and_decision_pairs',0),'метки триггера')
            counts = [(v.get('confusion') or {}).get(k) if n else '—' for k in ('TP','FP','TN','FN')]
            f = v.get('recall') or {}
            recall = _as_percent(_unsigned(f['numerator'],'recall'),_unsigned(f['denominator'],'recall')) if n and f else '—'
            methods.append((title, f'{n}/{total}', *counts, recall))
        report.table(('Триггер','Окна с меткой / план','TP','FP','TN','FN','Полнота'),methods)
        rate = trigger.get('comparable_periodic_rate') or {}
        if rate.get('within_tolerance') is False:
            actual = _finite(rate.get('abs_fraction_gap'),'разница долей')
            report.text(f'Частоты вызова не сопоставимы; разница {_fmt(actual*100 if actual is not None else None)} п. п.')
    forks, state2 = _optional_evidence(evidence,'forks','fork-report.json',execution,model)
    report.text(f'Ветви на 2,5 с: {state2}. Сравнение допускается только при совпадении состояния и выдержанном трекинге обеих ветвей.')
    if forks is not None:
        cover = forks.get('pair_coverage') or {}
        matched = _unsigned(cover.get('matched',0),'полные ветви')
        report.text(f'Ветви с совпавшим стартом и полным горизонтом: {matched}.')
        if matched:
            effect = forks.get('counterfactual_effect',{})
            report.table(('Предотвращён','Добавлен','Оба с контактом','Оба без контакта'),
                         [[_unsigned(effect.get(k,0),'число ветвей') for k in ('prevented','introduced','both_contact','both_clear')]])
    audit,state3 = _optional_evidence(evidence,'audit','packet-status.json',execution,model)
    report.text(f'Карточки объяснений: {state3}. Пустые формы не считаются результатом разметки.')
    if audit is not None:
        counts = audit.get('coverage_by_stratum') or {}
        report.text(f'Подготовлено карточек: {_unsigned(audit.get("card_count",0),"карточки")}.')
        names = {'contact':'контакт','safe_pass':'безопасное завершение','successful_intervention':'успешное вмешательство',
                 'false_alarm':'ложная тревога','late_reply':'поздний ответ','no_explanation':'нет объяснения'}
        report.table(('Случай','Подготовлено / план'),[(name,f'{_unsigned(counts[key]["prepared"],key)}/'
                                                           f'{_unsigned(counts[key]["planned"],key)}') for key,name in names.items()
                                                          if key in counts])
        ratings = evidence.path('audit/audit-score.json')
        if ratings is None:
            report.text('Нет подтверждённых оценок двух людей и согласованности.')
        else:
            report.text('Детальные оценки лежат вне отчёта. Наличие файла само по себе не подтверждает независимость оценщиков.')
    l2,state4 = _optional_evidence(evidence,'l2','l2-report.json',execution,model)
    report.text(f'L2 по отдельной выборке с эталонной траекторией: {state4}.')
    if l2 is not None:
        offsets = l2.get('per_offset') or []
        timings = [v.get('t_s') for v in offsets]
        if offsets and timings != [.5, 1., 1.5, 2., 2.5]:
            raise ValueError('L2-эталон имеет другую сетку отсчётов')
        report.table(('Горизонт, с','Среднее L2, м','Число точек'),[
            (_fmt(v['t_s']),_fmt(_finite(v.get('mean_l2_m'),'L2')),_unsigned(v['samples'],'точки')) for v in offsets])


def _remaining(report, prior, evidence, qualifier):
    if prior is not None:
        report.section('Предыдущие проезды Darwin — отдельная выборка')
        c = prior['coverage']
        report.text(f'Есть {_unsigned(c["with_terminal_referee_outcome"],"Darwin исходы")}/'
                    f'{_unsigned(c["planned"],"Darwin план")} исходов. Дарвиновская версия и рендер отличаются; '
                    'этот набор не входит в знаменатели, пары или интервалы Linux.')
    report.section('Что ещё требуется')
    report.text('Официальный Bench2Drive/CARLA: этот headless запуск не исполняет официальные маршруты. В пределах этого '
                'отчёта подтверждённых официальных эпизодов 0/4 400; локальные исходы Webots туда не добавляются.')
    report.text('Общее заключение по гипотезе требует подходящего стенда, полного парного покрытия, оценки чувствительности '
                'и периода независимой нагрузки, пригодного для измерения p95. Отсутствие контакта при потере проезда '
                'показываем отдельно, а не объявляем пользой.')
    files = sorted(evidence.sources.items())
    if qualifier is not evidence:
        files = [(f'Итог / {key}',digest) for key,digest in files]
        files.extend((f'Квалификация / {key}',digest) for key,digest in sorted(qualifier.sources.items()))
    report.table(('Вход отчёта','SHA-256'),files)


_CSS = '''
:root{color-scheme:light;--ink:#143046;--muted:#4b6178;--line:#dde7ec;--mint:#107669;--back:#f2f7f8}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:var(--back);font:16px/1.53 system-ui,sans-serif}
.layout{max-width:1260px;padding-inline:24px;margin:auto}header{background:#092940;color:#f5fbff;border-bottom:5px solid #21aa90}
header .layout{padding-block:40px 32px}.kicker{color:#8fddc8;font-size:.78rem;letter-spacing:.14em;font-weight:720}
h1{font-size:clamp(2rem,4.7vw,4rem);letter-spacing:-.043em;margin:.2rem 0}h2{font-size:clamp(1.35rem,3vw,2.1rem);letter-spacing:-.033em;margin:0 0 .7rem}
nav{display:flex;flex-wrap:wrap;gap:.45rem 1rem;padding-block:16px;font-size:.81rem}nav a{color:var(--mint)}
section{padding:clamp(16px,3vw,34px);border:1px solid var(--line);border-radius:.9rem;background:white;margin:0 0 1rem}
p{margin:.65rem 0 1rem}.notice{background:#e8f5f1;border-left:4px solid #1e947d;padding:.8rem 1rem;font-weight:610}
.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:.65rem;margin:1rem 0}table{width:100%;border-collapse:collapse;font-size:.85rem}
th,td{text-align:left;vertical-align:top;padding:.62rem .7rem;border-top:1px solid var(--line);overflow-wrap:anywhere;min-width:5rem}
thead th{background:#eaf2f4;border-top:0;font-weight:660}tbody tr:nth-child(even){background:#f8fbfc}
@media(max-width:580px){.layout{padding-inline:13px}header .layout{padding-block:22px}th,td{font-size:.77rem}}
@media print{body{background:white}header{background:white;color:var(--ink)}nav{display:none}.scroll{overflow:visible}section{border:0}}
'''


def build(root, output, prior_darwin=None, qualification_evidence=None):
    evidence = Evidence(root)
    execution = load_execution(evidence)
    model = load_model(evidence,execution)
    prior = None
    if prior_darwin is not None:
        with prior_darwin.open(encoding='utf-8') as stream:
            prior = json.load(stream, object_pairs_hook=_unique, parse_constant=_bad_constant)
        if prior.get('scope') != 'webots_local' or prior.get('stand',{}).get('system') != 'Darwin':
            raise ValueError('Дополнительный старый отчёт должен быть Darwin/Webots, не Linux')
    qualification = evidence if qualification_evidence is None else Evidence(qualification_evidence)
    q_execution = execution if qualification is evidence else load_execution(qualification)
    q_model = model if qualification is evidence else load_model(qualification,q_execution)
    document = _site_report(evidence,execution,model,prior,qualification,q_execution,q_model)
    title = 'Fast / Slow в Webots: Linux без окон'
    output.mkdir(parents=True, exist_ok=False)
    for filename, body in [('webots-headless-report.html',document.html(title)),('webots-headless-summary.md',document.markdown(title))]:
        (output/filename).write_text(body,encoding='utf-8')
    return tuple(output/name for name in ('webots-headless-report.html','webots-headless-summary.md'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--evidence',type=Path,required=True,help='directory with execution.json, model-preflight.json and study artifacts')
    parser.add_argument('--output',type=Path,required=True,help='new directory for standalone HTML and Markdown')
    parser.add_argument('--prior-darwin',type=Path,help='explicit optional context, never pooled')
    parser.add_argument('--qualification-evidence',type=Path,help='optional separate evidence root for Linux transfer A/D')
    args = parser.parse_args(argv)
    try:
        for path in build(args.evidence,args.output,args.prior_darwin,args.qualification_evidence):
            print(f'{_digest(path)}  {path.name}')
    except (OSError,ValueError,TypeError,KeyError) as error:
        parser.exit(2, f'webots headless report: {error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
