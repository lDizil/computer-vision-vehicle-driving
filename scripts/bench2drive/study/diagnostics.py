"""Offline study diagnostics; invocation: python -m study.diagnostics COMMAND."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile

from .diagnostics_audit import build_audit_kit, score_reviewers
from .diagnostics_io import file_sha256, read_json, read_rows, sha256, write_json
from .diagnostics_l2 import l2_report
from .diagnostics_timing import summarize_legacy_paced, timing_comparison
from .diagnostics_trigger import trigger_report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    tools = parser.add_subparsers(dest='command', required=True)
    timing = tools.add_parser('timing', help='compare independent wall-paced A and D traces')
    timing.add_argument('--fast-meta', type=Path, required=True)
    timing.add_argument('--fast-frames', type=Path, required=True)
    timing.add_argument('--hybrid-meta', type=Path, required=True)
    timing.add_argument('--hybrid-frames', type=Path, required=True)
    legacy = tools.add_parser('legacy-paced', help='summarize earlier local plant traces without qualifying thresholds')
    legacy.add_argument('traces', type=Path, nargs='*')
    legacy.add_argument('--v24-archive', type=Path, help='verify and read the four historical v24 traces from MV-evidence.zip')
    legacy.add_argument('--csv', type=Path, help='write comparative counts to a new CSV file')
    trigger = tools.add_parser('trigger', help='compare three trigger policies and matched counterfactual branches')
    l2 = tools.add_parser('l2', help='compare cleanly paired predictions and reference trajectories at five offsets')
    pack = tools.add_parser('audit-pack', help='freeze a blinded image/evidence packet and two reviewer forms')
    for sub in (trigger, l2, pack):
        sub.add_argument('--protocol', type=Path, required=True)
        sub.add_argument('--rows', type=Path, required=True)
    pack.add_argument('--assets', type=Path, required=True)
    pack.add_argument('--directory', type=Path, required=True, help='new output directory')
    score = tools.add_parser('audit-score', help='score two independent reviewers before reconciliation')
    for item in ('reference', 'first', 'second'):
        score.add_argument(f'--{item}', type=Path, required=True)
    for sub in (timing, legacy, trigger, l2, pack, score):
        sub.add_argument('--output', type=Path, help='write report JSON to a new file, otherwise stdout')
    args = parser.parse_args(argv)
    try:
        if args.command == 'timing':
            result = timing_comparison(_timing_files(args.fast_meta, args.fast_frames),
                                       _timing_files(args.hybrid_meta, args.hybrid_frames))
        elif args.command == 'legacy-paced':
            if bool(args.traces) == (args.v24_archive is not None):
                raise ValueError('legacy-paced needs either trace paths or --v24-archive')
            runs = (_legacy_archive(args.v24_archive) if args.v24_archive else
                    [{'sha256': file_sha256(path), **summarize_legacy_paced(read_json(path))} for path in args.traces])
            result = {'schema_version': 1, 'source': 'MV-evidence.zip' if args.v24_archive else 'legacy-paced', 'runs': runs}
            if args.csv is not None:
                _legacy_csv(args.csv, runs)
        elif args.command == 'trigger':
            result = trigger_report(read_json(args.protocol), read_rows(args.rows))
        elif args.command == 'l2':
            result = l2_report(read_json(args.protocol), read_rows(args.rows))
        elif args.command == 'audit-pack':
            result = build_audit_kit(read_json(args.protocol), read_rows(args.rows), args.assets, args.directory)
        else:
            result = score_reviewers(read_json(args.reference), read_json(args.first), read_json(args.second))
        if args.output is None:
            json.dump(result, sys.stdout, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False)
            print()
        else:
            write_json(args.output, result)
    except (OSError, ValueError, BadZipFile) as exc:
        parser.exit(2, f'diagnostics: {exc}\n')
    return 0


def _timing_files(meta_path, frames_path):
    meta = read_json(meta_path)
    if isinstance(meta, dict) and meta.get('trace_sha256') is not None and meta['trace_sha256'] != file_sha256(frames_path):
        raise ValueError('timing JSONL does not match the trace checksum in its manifest')
    return meta, read_rows(frames_path)


def _legacy_archive(path):
    names = [f'reports/hybrid-pace-intent-v24/v24/wall-{scene}-{mode}.json'
             for scene in ('occluded-exit', 'occluded-hold') for mode in ('fast', 'forward-surface-lab')]
    with ZipFile(path) as archive:
        sums = {}
        for line in _member(archive, 'SHA256SUMS', 5_000_000).decode().splitlines():
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) != 2 or parts[1] in sums:
                raise ValueError('malformed archive SHA256SUMS')
            sums[parts[1]] = sha256(parts[0], 'archive member digest')
        reports = []
        for name in names:
            raw = _member(archive, name, 5_000_000)
            digest = hashlib.sha256(raw).hexdigest()
            if sums.get(name) != digest:
                raise ValueError(f'archive trace checksum mismatch: {name}')
            reports.append({'archive_path': name, 'sha256': digest, **summarize_legacy_paced(json.loads(raw))})
    return reports


def _member(archive, name, limit):
    if archive.namelist().count(name) != 1 or archive.getinfo(name).file_size > limit:
        raise ValueError(f'missing, duplicate or oversized archive member: {name}')
    return archive.read(name)


def _legacy_csv(path, runs):
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['scenario', 'mode', 'capture_opportunities', 'physics_ticks', 'protective_watchdog_ticks',
                         'new_bound_replies', 'p95_new_bound_reply_interval_ms', 'progress_m', 'termination',
                         'any_contact', 'reached_goal', 'timing_qualification'])
        for run in runs:
            commands, outcome = run['command_counts'], run['outcome']
            p95 = run['new_bound_reply_interval_ms']['p95']
            writer.writerow([run['branch'], run['mode'], run['capture_opportunities'], run['physics_ticks'],
                             commands.get('watchdog_brake', 0), commands.get('new_bound_reply', 0),
                             round(p95, 4) if p95 is not None else None, round(outcome['progress_m'], 4),
                             outcome['termination'], outcome['any_contact'], outcome['reached_goal'],
                             run['qualification_status']])


if __name__ == '__main__':
    raise SystemExit(main())
