"""Local, dependency-free readers for the study's diagnostics."""

import hashlib
import json
import math
import re


def canonical_sha256(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream, object_pairs_hook=_unique_object, parse_constant=_bad_constant)


def read_rows(path):
    with path.open(encoding='utf-8') as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                yield obj(json.loads(line, object_pairs_hook=_unique_object, parse_constant=_bad_constant),
                          'row')
            except ValueError as exc:
                raise ValueError(f'{path}:{line_no}: {exc}') from exc


def write_json(path, value):
    with path.open('x', encoding='utf-8') as out:
        json.dump(value, out, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False)
        out.write('\n')


def keyed_rows(rows, field):
    result = {}
    for row in rows:
        key = label(obj(row, 'row').get(field), field)
        if key in result:
            raise ValueError(f'duplicate {field}: {key}')
        result[key] = row
    return result


def obj(value, field):
    if not isinstance(value, dict):
        raise ValueError(f'{field}: expected an object')
    return value


def array(value, field):
    if not isinstance(value, list):
        raise ValueError(f'{field}: expected an array')
    return value


def label(value, field):
    if not isinstance(value, str) or not value.strip() or len(value) > 1024:
        raise ValueError(f'{field}: expected a nonempty string (up to 1024 characters)')
    return value


def sha256(value, field):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value):
        raise ValueError(f'{field}: expected a lowercase SHA-256')
    return value


def integer(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{field}: expected an integer >= {minimum}')
    return value


def number(value, field, minimum=None, maximum=None):
    if type(value) not in (int, float):
        raise ValueError(f'{field}: expected a finite number')
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f'{field}: expected a finite number') from exc
    if not math.isfinite(value):
        raise ValueError(f'{field}: expected a finite number')
    if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
        raise ValueError(f'{field}: out of range')
    return value


def flag(value, field):
    if type(value) is not bool:
        raise ValueError(f'{field}: expected a boolean')
    return value


def enum(value, choices, field):
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f'{field}: expected one of {", ".join(choices)}')
    return value


def optional(check, value, field):
    return None if value is None else check(value, field)


def versioned(value):
    if integer(obj(value, 'manifest').get('schema_version'), 'schema_version') != 1:
        raise ValueError('unsupported schema_version')
    return value


def fraction(count, total):
    return {'numerator': count, 'denominator': total, 'fraction': count / total if total else None}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON key: {key}')
        result[key] = value
    return result


def _bad_constant(value):
    raise ValueError(f'not a finite JSON number: {value}')
