"""Summarize the sampled local A/D pace diagnostic (never qualifies CARLA)."""

import argparse
import csv
import json
from math import ceil
from pathlib import Path

from study.diagnostics_io import read_json, write_json


_CASES = ('A','D')


def summarize(trace, log, mode):
    if trace['schema'] != 'mv-paced-handover-v1' or trace['mode'] != mode or trace['config']['wall_rate'] != 1.:
        raise ValueError('Expected the mode-bound local 1× trace with actual application ticks')
    ticks, captures, metrics = (trace[k] for k in ('ticks','captures','metrics'))
    if not ticks or not captures:
        raise ValueError('No local capture or application ticks')
    frames = [c['worker'] for c in captures if c.get('worker') is not None]
    seen = {f['slow_request_id'] for f in frames if f.get('trigger') == 'launched'}
    arrivals = {}
    with log.open(encoding='utf-8',errors='replace') as stream:
        for line in stream:
            if not line.startswith('MV_SLOW_COMPLETION '):
                continue
            item = json.loads(line[len('MV_SLOW_COMPLETION '):])
            key = item['request_id']
            if key not in seen or key in arrivals:
                raise ValueError('Duplicate or foreign Slow completion in diagnostic log')
            arrivals[key] = item
    latency = sorted(1000 * (v['end_s']-v['start_s']) for v in arrivals.values() if v['status']=='returned')
    fresh = [x['issued_wall_s'] for x in ticks if x['applied']['source']=='new_bound_reply'
             and x['applied']['status']=='candidate']
    gaps = sorted(1000 * (b-a) for a,b in zip(fresh,fresh[1:]))
    row = dict(mode=mode,scope='mac_local_1x_2_hz_sampled_only',physical_ticks=len(ticks),
               wall_duration_s=metrics['wall_elapsed_s'],capture_opportunities=len(captures),worker_receipts=len(frames),
               slow_launches=len(seen),slow_launch_share=len(seen)/len(captures),
               slow_overlap_cooldown=sum(f.get('trigger')=='overlap_cooldown' for f in frames),
               slow_visibility_cooldown=sum(f.get('trigger')=='visibility_cooldown' for f in frames),
               slow_busy=sum(f.get('trigger')=='busy' for f in frames),slow_completion_receipts=len(latency),
               slow_missing_end=len(seen)-len(latency),slow_executed_commands=metrics['leased_primary_admissions']+metrics.get('accepted_slow_revisions',0),
               slow_receipts_within_300_ms=sum(t<=300 for t in latency),candidate_fresh_commands=len(fresh),
               fresh_candidate_intervals=len(gaps),protective_watchdog_ticks=metrics['command_tick_counts'].get('watchdog_brake',0),
               late_capture_replies=metrics['capture_dispositions'].get('replaced_or_late',0),
               busy_captures=metrics['capture_dispositions'].get('worker_or_render_busy',0),progress_m=metrics['progress_m'],
               contact_us=metrics['first_contact_us'],outcome=metrics['termination'])
    for quant in (50,95,99):
        for label, series in (('slow_model_duration',latency),('candidate_interarrival',gaps)):
            row[f'{label}_p{quant}_ms'] = round(series[ceil(len(series)*quant/100)-1],1) if series else None
    return row


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='directory with A.json, D.json and their matching worker logs')
    parser.add_argument('--json', type=Path, required=True)
    parser.add_argument('--csv', type=Path, required=True)
    args=parser.parse_args(argv)
    traces = {mode:read_json(args.run/f'{mode}.json') for mode in _CASES}
    common_profiles = [{k:v for k,v in traces[m]['config'].items() if k!='nonblocking_review_enabled'} for m in _CASES]
    if (common_profiles[0]!=common_profiles[1] or any(traces['A'][k]!=traces['D'][k]
            for k in ('branch','prehistory_camera','handover','manifest_sha256'))):
        parser.error('Paired local A/D do not share the same initial conditions')
    rows = [summarize(traces[mode],args.run/f'{mode}-worker.log',mode) for mode in _CASES]
    write_json(args.json,rows)
    with args.csv.open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
