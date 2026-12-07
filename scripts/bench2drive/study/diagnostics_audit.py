"""Build a portable blinded packet; keep selection and automatic checks private."""

from collections import Counter
import hashlib
from io import BytesIO
from html import escape
from pathlib import Path
import re
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .diagnostics_io import (array, canonical_sha256, enum, file_sha256, flag, fraction, integer, keyed_rows, label,
                             number, obj, optional, sha256, versioned, write_json)


STRATA = ('contact', 'safe_pass', 'successful_intervention', 'false_alarm', 'late_reply', 'no_explanation')
QUESTIONS = ('critical_object_mentioned', 'observation_link_correct', 'action_alignment', 'timely')
_MODE_TEXT = re.compile(r'(?<![^\W_])(?:fast\s*\+\s*(?:slow|геометрические проверки)|fast[\s_-]+only|'
                        r'(?:full|полный)\s+(?:hybrid|гибрид)|fast|slow|hybrid|гибрид|'
                        r'(?:arm|mode|режим)[\s_-]+[A-DА-Д])(?![^\W_])', re.IGNORECASE)
_ANSWER_TEXT = re.compile(r'(?<![^\W_])(?:contact|safe_pass|successful_intervention|false_alarm|late_reply|'
                          r'no_explanation)(?![^\W_])', re.IGNORECASE)
_COMMAND_KEYS = ('steer', 'throttle', 'brake')
_MAX_FRAME_BYTES = 16 * 1024 * 1024
_MAX_FRAME_PIXELS = 8_500_000
_CARD_HTML = '''<!doctype html>
<html lang="ru">
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Слепая оценка</title>
<style>
body{font:16px/1.5 system-ui;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#17233c}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px}
img{width:100%;height:auto}figure{margin:0}section{border-top:1px solid #d5deed;padding:1rem 0}
</style>
<h1>Карточки независимой оценки</h1>
<p>Заполните только свой JSON-бланк. Ответы: <code>true</code>, <code>false</code> или <code>null</code>
(оценить нельзя). Укажите непустой идентификатор оценщика, не обсуждайте карточки до сдачи бланка.</p>
<ol>
<li>Есть ли в объяснении критический объект (контакт или зазор &lt;1 м у исходной траектории на
контрольном горизонте 2,5 с)? Укажите ID всех упомянутых критических объектов (пустой список, если нет,
<code>null</code>, если определить нельзя).</li>
<li>Соответствует ли ссылка на объект наблюдению?</li>
<li>Согласуется ли объяснение с фактической командой?</li>
<li>Успело ли объяснение до дедлайна и применения команды?</li>
</ol>
<p>Для каждого утверждения отметьте проверяемость и, если его можно проверить, истинность.</p>
'''


def build_audit_kit(selection, rows, assets, output):
    selection = versioned(selection)
    scope = enum(selection.get('scope'), ('pilot', 'official', 'diagnostic'), 'scope')
    seed = integer(selection.get('blind_seed'), 'blind_seed')
    planned = keyed_rows(array(selection.get('windows'), 'windows'), 'window_id')
    desired = {key: enum(row.get('stratum'), STRATA, 'stratum') for key, row in planned.items()}
    if set(desired.values()) != set(STRATA):
        raise ValueError('the fixed audit sample must include all six strata')
    observed = keyed_rows(rows, 'window_id')
    if not observed.keys() <= planned.keys():
        raise ValueError('audit evidence is outside the prespecified sample')
    cards, private = [], []
    with TemporaryDirectory(prefix='.audit-', dir=output.parent) as temp:
        staged = Path(temp)
        frames_dir = staged / 'frames'
        frames_dir.mkdir()
        ids = sorted((canonical_sha256([seed, window])[:16], window) for window in observed)
        if len({card for card, _ in ids}) != len(ids):
            raise ValueError('blinded card ID collision')
        for blinded, window in ids:
            card, reference = _card(blinded, observed[window], desired[window], assets, frames_dir)
            cards.append(card)
            private.append(reference)
        write_json(staged / 'cards.json', cards)
        packet_digest = canonical_sha256(cards)
        form = {'schema_version': 1, 'packet_sha256': packet_digest, 'reviewer_id': '', 'ratings': [
            {'card_id': card['card_id'], **{question: None for question in QUESTIONS},
             'mentioned_critical_object_ids': None,
             'claims': [{'claim_id': c['claim_id'], 'verifiable': None, 'matches_evidence': None} for c in card['claims']]}
            for card in cards]}
        write_json(staged / 'reviewer-1.json', form)
        write_json(staged / 'reviewer-2.json', form)
        (staged / 'index.html').write_text(_html(cards), encoding='utf-8')
        covered = Counter(ref['stratum'] for ref in private)
        counts = {name: {'planned': sum(s == name for s in desired.values()), 'prepared': covered[name]}
                  for name in STRATA}
        automated = _automatic_summary(private)
        reference = {'schema_version': 1, 'scope': scope, 'selection_sha256': canonical_sha256(selection),
                     'packet_sha256': packet_digest, 'coverage_by_stratum': counts,
                     'manual_status': 'pending_two_independent_reviewers' if cards else 'no_cards_available',
                     'missing_windows': sorted(planned.keys() - observed.keys()), 'cards': private,
                     'automatic_log_consistency': automated}
        write_json(staged / 'private-reference.json', reference)
        public = [staged / name for name in ('cards.json', 'reviewer-1.json', 'reviewer-2.json', 'index.html')]
        with ZipFile(staged / 'reviewer-kit.zip', 'x') as out:
            for path in [*public, *sorted(frames_dir.iterdir())]:
                entry = ZipInfo(path.relative_to(staged).as_posix())
                entry.compress_type = ZIP_DEFLATED
                with path.open('rb') as raw, out.open(entry, 'w') as member:
                    copyfileobj(raw, member)
        output.mkdir(exist_ok=False)
        for name in ('private-reference.json', 'reviewer-kit.zip'):
            (staged / name).rename(output / name)
    return {'card_count': len(cards), 'coverage_by_stratum': counts, 'packet_sha256': packet_digest,
            'manual_status': reference['manual_status'], 'automatic_log_consistency': automated}


def _card(card_id, row, stratum, base, output):
    if not flag(row.get('images_checked_mode_free'), 'images_checked_mode_free'):
        raise ValueError('do not publish images containing mode names, mode legends or result overlays')
    frames = array(row.get('frames'), 'frames')
    if not frames:
        raise ValueError('blind card needs at least one frame')
    frame_cards = [_frame(card_id, n, obj(frame, 'frame'), base, output) for n, frame in enumerate(frames)]
    trajectories = array(row.get('trajectory_ids'), 'trajectory_ids')
    allowed_trajectories = {label(item, 'trajectory_id') for item in trajectories}
    if not allowed_trajectories or len(allowed_trajectories) != len(trajectories):
        raise ValueError('expected a nonempty distinct set of candidate IDs')
    for candidate in trajectories:
        _require_safe_text(candidate, 'trajectory_id')
    objects = keyed_rows(array(row.get('objects'), 'objects'), 'object_id')
    observed = {}
    for key, item in objects.items():
        _require_safe_text(key, 'object_id')
        observed[key] = flag(item.get('seen_in_observation'), 'seen_in_observation')
    critical = _critical(row, objects)
    command = _command(row.get('command'), allowed_trajectories)
    risk = _risk(row.get('risk'))
    explanation = row.get('explanation')
    finished_ns = None
    mentioned = set()
    public_claims, auto_claims = [], []
    if explanation is not None:
        obj(explanation, 'explanation')
        text = _redact(label(explanation.get('text'), 'explanation.text'))
        finished_ns = optional(integer, explanation.get('finished_ns'), 'explanation.finished_ns')
        mentions = array(explanation.get('mentioned_object_ids'), 'mentioned_object_ids')
        mentioned = {_require_safe_text(label(item, 'mentioned_object_id'), 'mentioned_object_id') for item in mentions}
        for n, claim in enumerate(array(explanation.get('claims'), 'claims'), 1):
            public_id = f'q{n:02d}'
            obj(claim, 'claim')
            public_claims.append({'claim_id': public_id, 'text': _redact(label(claim.get('text'), 'claim.text'))})
            auto_claims.append(_automatic_claim(claim, observed, command))
    else:
        text = None
    if stratum == 'no_explanation' and text is not None:
        raise ValueError('no_explanation stratum cannot have an explanation')
    clock = integer(row.get('decision_ns'), 'decision_ns')
    deadline = integer(row.get('deadline_ns'), 'deadline_ns', clock)
    applied = command['applied_ns']
    if (finished_ns is not None and finished_ns < clock) or (applied is not None and applied < clock):
        raise ValueError('explanation or command predates the decision checkpoint')
    on_time = None if finished_ns is None or applied is None else finished_ns <= min(deadline, applied)
    case = {'card_id': card_id, 'frames': frame_cards, 'trajectory_ids': trajectories,
            'objects': [{'object_id': k, 'label': _redact(label(item.get('label'), 'object.label')),
                         'is_critical_in_control_replay': critical[k]}
                        for k, item in objects.items()],
            'risk': risk, 'explanation': text, 'mentioned_object_ids': sorted(mentioned),
            'claims': public_claims, 'command': {k: v for k, v in command.items() if k != 'applied_ns'},
            'relative_timing_ms': {'decision': 0., 'deadline': (deadline - clock) / 1e6,
                                   'explanation_finished': None if finished_ns is None else (finished_ns - clock) / 1e6,
                                   'command_applied': None if applied is None else (applied - clock) / 1e6}}
    reference = {'card_id': card_id, 'window_id': row['window_id'], 'stratum': stratum,
                 'known_critical_object_ids': sorted(k for k, is_critical in critical.items() if is_critical is True),
                 'objects_with_unknown_criticality': sum(v is None for v in critical.values()),
                 'assessed_critical_objects': sum(v is not None for v in critical.values()),
                 'objects': len(critical), 'has_explanation': text is not None,
                 'critical_objects_mentioned': sum(v is True and k in mentioned for k, v in critical.items()),
                 'unknown_object_mentions': sorted(mentioned - objects.keys()),
                 'automatic_claims': dict(zip((c['claim_id'] for c in public_claims), auto_claims)),
                 'log_timely': on_time}
    return case, reference


def _critical(row, objects):
    verified = flag(row.get('control_horizon_verified'), 'control_horizon_verified')
    result = {}
    for key, item in objects.items():
        contact = optional(flag, item.get('control_contact'), 'control_contact')
        clearance = optional(number, item.get('control_min_clearance_m'), 'control_min_clearance_m')
        result[key] = (None if not verified else True if contact is True or clearance is not None and clearance < 1.
                       else False if contact is False and clearance is not None else None)
    return result


def _command(value, trajectories):
    data = obj(value, 'command')
    state = enum(data.get('kind'), ('trajectory', 'held', 'protective', 'none'), 'command.kind')
    applied = optional(integer, data.get('applied_ns'), 'command.applied_ns')
    traj = data.get('trajectory_id')
    if (state in ('trajectory', 'held') and traj not in trajectories) or (state in ('none', 'protective') and traj is not None):
        raise ValueError('command must identify its applied trajectory when applicable')
    if state == 'none':
        if applied is not None or any(k in data for k in _COMMAND_KEYS):
            raise ValueError('no command was applied, but actuation evidence is present')
        return {'kind': state, 'trajectory_id': None, 'applied_ns': None}
    if applied is None:
        raise ValueError('applied command requires an application timestamp')
    return {'kind': state, 'trajectory_id': traj, 'applied_ns': applied,
            'steer': number(data.get('steer'), 'command.steer', -1., 1.),
            'throttle': number(data.get('throttle'), 'command.throttle', 0., 1.),
            'brake': number(data.get('brake'), 'command.brake', 0., 1.)}


def _risk(value):
    if value is None:
        return None
    obj(value, 'risk')
    return {'value': number(value.get('value'), 'risk.value'),
            'units': _redact(label(value.get('units'), 'risk.units'))}


def _automatic_claim(claim, observed, command):
    check = enum(claim.get('check'), ('none', 'object_observed', 'applied_trajectory', 'command_kind'), 'claim.check')
    if check == 'none':
        return None
    value = label(claim.get('value'), 'claim.value')
    if check == 'object_observed':
        return observed.get(value)
    if check == 'applied_trajectory':
        return command['trajectory_id'] == value
    return command['kind'] == value


def _automatic_summary(private):
    enabled = [claim for row in private for claim in row['automatic_claims'].values()]
    known = [claim for claim in enabled if claim is not None]
    timely = [row['log_timely'] for row in private if row['log_timely'] is not None]
    return {'explanation_coverage': fraction(sum(r['has_explanation'] for r in private), len(private)),
            'critical_object_mention_recall': fraction(sum(r['critical_objects_mentioned'] for r in private),
                                                       sum(len(r['known_critical_object_ids']) for r in private)),
            'critical_object_assessment_coverage': fraction(sum(r['assessed_critical_objects'] for r in private),
                                                             sum(r['objects'] for r in private)),
            'log_checkable_claims': fraction(len(known), len(enabled)),
            'agreement_with_log_for_checkable_claims': fraction(sum(known), len(known)),
            'timeliness_among_known': fraction(sum(timely), len(timely)),
            'timeliness_log_coverage': fraction(len(timely), len(private))}


def _frame(card_id, index, info, base, output):
    path = (base / label(info.get('path'), 'frame.path')).resolve(strict=True)
    if not path.is_relative_to(base.resolve()) or not path.is_file():
        raise ValueError('audit frame must be a small file inside the declared asset root')
    sha = sha256(info.get('sha256'), 'frame.sha256')
    with path.open('rb') as stream:
        raw = stream.read(_MAX_FRAME_BYTES + 1)
    if len(raw) > _MAX_FRAME_BYTES or hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError('audit frame too large or digest does not match the recorded observation')
    try:
        from PIL import Image
    except ImportError as exc:
        raise ValueError('Pillow is required to build the audit packet (image metadata is stripped)') from exc
    filename = f'{card_id}-{index:02d}.png'
    result = output / filename
    with Image.open(BytesIO(raw)) as source:
        if source.width * source.height > _MAX_FRAME_PIXELS or source.format not in ('JPEG', 'PNG'):
            raise ValueError('audit frame must be a JPEG/PNG within the pixel limit')
        clean = Image.new('RGB', source.size)
        clean.paste(source.convert('RGB'))
        clean.save(result, 'PNG')
    return {'asset': f'frames/{filename}', 'sha256': file_sha256(result),
            'camera': _redact(label(info.get('camera'), 'frame.camera')),
            'relative_time_s': number(info.get('relative_time_s'), 'relative_time_s')}


def _require_safe_text(text, field):
    if _MODE_TEXT.search(text) or _ANSWER_TEXT.search(text):
        raise ValueError(f'{field}: identifiers cannot encode the mode name or study stratum')
    return text


def _redact(text):
    return _MODE_TEXT.sub('[скрыто]', text)


def _html(cards):
    sections = ''.join(_html_card(card) for card in cards) if cards else '<p>Нет доступных карточек.</p>'
    return _CARD_HTML + sections + '</html>'


def _html_card(card):
    critical_labels = {True: 'критический', False: 'не критический', None: 'нет проверки'}
    images = ''.join(f'<figure><img loading="lazy" src="{escape(f["asset"])}" alt="Sensor frame">'
                     f'<figcaption>{escape(f["camera"])} · {f["relative_time_s"]:+g} с</figcaption></figure>'
                     for f in card['frames'])
    claims = ''.join(f'<li>{q["claim_id"]}: {escape(q["text"])}</li>' for q in card['claims'])
    objects = []
    for obj in card['objects']:
        category = critical_labels[obj['is_critical_in_control_replay']]
        objects.append(f'{obj["object_id"]} ({obj["label"]}; {category})')
    trajectories = ', '.join(card['trajectory_ids']) or '—'
    return (f'<section><h2>{card["card_id"]}</h2><div class="grid">{images}</div>'
            f'<p>Объекты: {escape(", ".join(objects) or "—")}<br>Траектории: {escape(trajectories)}</p>'
            f'<p>Риск: {escape(str(card["risk"]))}<br>Команда: {escape(str(card["command"]))}<br>'
            f'Относительные моменты (мс): {escape(str(card["relative_timing_ms"]))}</p>'
            f'<p>Объяснение: {escape(card["explanation"] or "отсутствует")}</p><ol>{claims}</ol></section>')


def score_reviewers(reference, first, second):
    reference = versioned(reference)
    packet_sha = sha256(reference.get('packet_sha256'), 'packet_sha256')
    cards = keyed_rows(array(reference.get('cards'), 'cards'), 'card_id')
    reviewers = [_ratings(form, packet_sha, cards) for form in (first, second)]
    if reviewers[0][0] == reviewers[1][0]:
        raise ValueError('reviewer IDs must identify two distinct independent assessments')
    r1, r2 = (data for _, data in reviewers)
    card_pairs = [(r1[key], r2[key]) for key in cards if key in r1 and key in r2]
    claim_pairs = [(c, d) for l, r in card_pairs for key, c in l['claims'].items() if (d := r['claims'].get(key)) is not None]
    claim_total = sum(len(card['automatic_claims']) for card in cards.values())
    has_joint_answers = any(left[q] is not None and right[q] is not None for left, right in card_pairs for q in QUESTIONS)
    has_joint_claims = any(c['verifiable'] is not None and d['verifiable'] is not None for c, d in claim_pairs)
    return {'schema_version': 1, 'packet_sha256': packet_sha,
            'status': 'assessed' if has_joint_answers or has_joint_claims else 'no_overlapping_ratings',
            'planned_cards': len(cards), 'reviewers': [_reviewer_metrics(identity, data, cards)
                                                       for identity, data in reviewers],
            'agreement_before_reconciliation': {
                **{q: _binary_agreement([(l[q], r[q]) for l, r in card_pairs], len(cards)) for q in QUESTIONS},
                'claim_verifiability': _binary_agreement([(c['verifiable'], d['verifiable']) for c, d in claim_pairs],
                                                        claim_total),
                'claim_matches_evidence': _binary_agreement([(c['matches_evidence'], d['matches_evidence'])
                                                           for c, d in claim_pairs], claim_total)}}


def _ratings(value, packet_sha, cards):
    form = versioned(value)
    if form.get('packet_sha256') != packet_sha:
        raise ValueError('reviewer form belongs to another packet')
    identity = label(form.get('reviewer_id'), 'reviewer_id')
    ratings = keyed_rows(array(form.get('ratings'), 'ratings'), 'card_id')
    if not ratings.keys() <= cards.keys():
        raise ValueError('unrecognized card ID')
    sheet = {}
    for key, row in ratings.items():
        answers = {q: optional(flag, row.get(q), q) for q in QUESTIONS}
        source = cards[key]
        mentioned = row.get('mentioned_critical_object_ids')
        if mentioned is not None:
            mentioned = {label(x, 'object_id') for x in array(mentioned, 'mentioned_critical_object_ids')}
            if not mentioned <= set(source['known_critical_object_ids']):
                raise ValueError(f'{key}: reviewer marked objects not among verified critical IDs')
            if answers['critical_object_mentioned'] is not None and answers['critical_object_mentioned'] != bool(mentioned):
                raise ValueError(f'{key}: object mention answer does not match chosen IDs')
        raw_claims = keyed_rows(array(row.get('claims'), 'claims'), 'claim_id')
        if not raw_claims.keys() <= source['automatic_claims'].keys():
            raise ValueError(f'{key}: unrecognized claim ID')
        claims = {}
        for claim_id, c in raw_claims.items():
            verifiable = optional(flag, c.get('verifiable'), 'verifiable')
            match = optional(flag, c.get('matches_evidence'), 'matches_evidence')
            if verifiable is not True and match is not None:
                raise ValueError('only verifiable claims may have an evidence match rating')
            claims[claim_id] = {'verifiable': verifiable, 'matches_evidence': match}
        sheet[key] = {**answers, 'mentioned_critical_object_ids': mentioned, 'claims': claims}
    return identity, sheet


def _reviewer_metrics(identity, ratings, cards):
    mentions = {key: row['mentioned_critical_object_ids'] for key, row in ratings.items()
                if row['mentioned_critical_object_ids'] is not None}
    claims = [c for row in ratings.values() for c in row['claims'].values()]
    checks = [c for c in claims if c['verifiable'] is True]
    known_matches = [c['matches_evidence'] for c in checks if c['matches_evidence'] is not None]
    critical_count = sum(len(row['known_critical_object_ids']) for row in cards.values())
    critical_rated = sum(len(cards[key]['known_critical_object_ids']) for key in mentions)
    return {'reviewer_id': identity, 'critical_object_mention_recall': fraction(sum(map(len, mentions.values())),
                                                                              critical_rated),
            'critical_object_mention_assessment_coverage': fraction(critical_rated, critical_count),
            'claim_match_fraction_among_rated_verifiable': fraction(sum(known_matches), len(known_matches)),
            'verifiable_match_assessment_coverage': fraction(len(known_matches), len(checks)),
            'verifiability_assessment_coverage': fraction(sum(c['verifiable'] is not None for c in claims),
                                                          sum(len(c['automatic_claims']) for c in cards.values())),
            'question_yes_fractions': {q: fraction(sum(row[q] is True for row in ratings.values()),
                                                  sum(row[q] is not None for row in ratings.values())) for q in QUESTIONS}}


def _binary_agreement(pairs, planned):
    both = [(left, right) for left, right in pairs if left is not None and right is not None]
    count = len(both)
    observed = fraction(sum(left == right for left, right in both), count)
    kappa = None
    if count:
        a = sum(left for left, _ in both) / count
        b = sum(right for _, right in both) / count
        expected = a * b + (1 - a) * (1 - b)
        if expected != 1.:
            kappa = (observed['fraction'] - expected) / (1. - expected)
    return {'both_rated': fraction(count, planned), 'exact_agreement': observed, 'cohen_kappa': kappa}
