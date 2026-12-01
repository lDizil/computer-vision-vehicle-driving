"""Evaluate observed rays through fixed Fast box hypotheses without replacing a command."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2

from carla_wire import OVERLAP_LAB_PROFILES
from replay_handover import reconstruct, reconstruct_reframed
from survey_pace_replay import _AUDIT_SHA256, _TRACES, ready_from_record
from hybrid_drive.experiments.box_reobservation import observe_opaque_core
from hybrid_drive.fast.forecast_proposals import ForecastObject


_ARM='occluded-exit-forward-surface-lab'
_BOXES={4.5:('cell-6-16','cell-9-16'),5.:('cell-6-16','cell-9-16'),5.5:('cell-6-16',)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces',required=True,type=Path)
    parser.add_argument('--native-plans',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--camera-profile',choices=('near_stereo',*OVERLAP_LAB_PROFILES),default='near_stereo')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    raw=args.native_plans.read_bytes()
    if sha256(raw).hexdigest()!=_AUDIT_SHA256:
        raise ValueError('Native audit bytes do not match the fixed V15 trace')
    trace=(args.traces/f'handover-{_ARM}.json').read_bytes()
    if sha256(trace).hexdigest()!=_TRACES[_ARM][0]:
        raise ValueError('The reactive capture and plan identities disagree')
    rows=[json.loads(line) for line in raw.splitlines()]
    frames={a['t']:a for a in rows if a['label']==_ARM and a['t'] in _BOXES}
    if set(frames)!=set(_BOXES):
        raise ValueError('The fixed window needs each causal native plan')
    report=[]
    data=json.loads(trace)
    if args.camera_profile=='near_stereo':
        inputs=((when,raw,pair,row,raw,pair) for when,raw,pair,row in reconstruct(_ARM,data))
    else:
        inputs=reconstruct_reframed(_ARM,data,args.camera_profile)
    for when,packet,pair,row,survey_packet,survey_pair in inputs:
        if when not in _BOXES:
            continue
        record=frames[when]
        if (record['source_sha256'],record['plan_sha256'])!=(packet.sha256,row['worker']['plan_sha256']):
            raise ValueError('Missing provenance for the source box hypothesis')
        ready=ready_from_record(record,pair)
        boxes={k['object_id']:ForecastObject(**k) for k in record['objects']}
        for key in _BOXES[when]:
            started=perf_counter()
            finding=observe_opaque_core(survey_pair.current.high,survey_pair.previous.high,boxes[key])
            report.append({'t_s':when,'plan_sha256':ready.plan.candidates_hash,'wire_sha256':packet.sha256,
                           'survey_wire_sha256':survey_packet.sha256,'wall_s':perf_counter()-started,'observation':asdict(finding)})
    if len(report)!=sum(map(len,_BOXES.values())):
        raise ValueError('Incomplete selected box window')
    with args.output.open('x') as dst:
        json.dump({'schema':'mv-opaque-core-survey-v1','scope':'independent optical evidence only; no control',
                   'trace_sha256':sha256(trace).hexdigest(),'audit_sha256':_AUDIT_SHA256,
                   'camera_profile':args.camera_profile,'measurements':report},
                  dst,indent=2,sort_keys=True,allow_nan=False)


if __name__=='__main__':
    main()
