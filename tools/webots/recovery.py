"""Analyze pinned Webots runs that include a witnessed pre-controller retry."""

from hashlib import sha256
from pathlib import Path
import re
import sys
from types import ModuleType


HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1] / 'scripts/webots/study.py'
BASE_SHA = '4ed9ad64c8690622202489e505688205fef0eb79ac23a57282a6d304bd84ff45'
PATCH_SHA = 'b1d09c368c12c674e008ee9b63e10f68dcfad3740e3349d43d1c26a23b3f55a8'
OVERLAY_SHA = 'dfa1ee950ceb16a7ceef5e5ccebd05951b644550f9626931f760ca3a9a7aef85'
HUNK = re.compile(rb'@@ -(\d+),(\d+) \+(\d+),(\d+) @@.*')


def apply_overlay(source, diff):
    if sha256(source).hexdigest() != BASE_SHA or sha256(diff).hexdigest() != PATCH_SHA:
        raise ValueError('startup recovery requires the exact pinned study and patch')
    original = source.splitlines(keepends=True)
    lines = iter(diff.splitlines(keepends=True)[2:])
    result, start = [], 0
    for header in lines:
        match = HUNK.fullmatch(header.rstrip(b'\n'))
        if match is None:
            raise ValueError('bad startup recovery patch header')
        old, consumed, new, added = map(int, match.groups())
        end = old - 1 + consumed
        if old <= start or end > len(original):
            raise ValueError('startup recovery hunk falls outside the pinned source')
        result.extend(original[start:old - 1])
        if len(result) != new - 1:
            raise ValueError('startup recovery patch offset mismatch')
        start = old - 1
        count = len(result) + added
        while start < end or len(result) < count:
            line = next(lines, b'')
            kind, data = (b' ', b'\n') if line == b'\n' else (line[:1], line[1:])
            if kind in (b' ', b'-'):
                if start >= end or original[start] != data:
                    raise ValueError('startup recovery hunk context mismatch')
                start += 1
            if kind in (b' ', b'+'):
                result.append(data)
            if kind not in (b' ', b'-', b'+') or len(result) > count:
                raise ValueError('startup recovery patch body mismatch')
    result.extend(original[start:])
    output = b''.join(result)
    if sha256(output).hexdigest() != OVERLAY_SHA:
        raise ValueError('startup recovery output digest mismatch')
    return output


def load_study():
    source = apply_overlay(STUDY.read_bytes(), (HERE / 'attested-startup.patch').read_bytes())
    module = ModuleType('_mv_webots_recovery_study')
    module.__file__ = str(STUDY)
    exec(compile(source, str(STUDY), 'exec'), module.__dict__)
    return module


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    commands = {'analyze', 'attest-startup-crash'}
    if not args or args[0] in ('-h', '--help'):
        print('usage: recovery.py {analyze,attest-startup-crash} --run PATH ...\n'
              'Reproduce results or record evidence; never starts Webots.')
        return 0
    if args[0] not in commands or any(arg.startswith('--launch') for arg in args[1:]):
        raise SystemExit('startup recovery does not launch Webots')
    try:
        return load_study().main(args)
    except (OSError, ValueError) as exc:
        raise SystemExit(f'Webots startup recovery: {exc}') from exc


if __name__ == '__main__':
    raise SystemExit(main())
