"""Per-tick evidence survives a driver process killed on the terminal Webots tick."""

from dataclasses import dataclass
import json
from math import isclose, isfinite
import re


MAX_ROW = 32 * 1024
MAX_TICKS = 600
HASH = re.compile(r'[a-f0-9]{64}\Z')
CAMERAS = {'CAM_F0','CAM_L0','CAM_R0','CAM_L2','CAM_R2','CAM_B0'}
OBSERVATION = {'frame_id','sim_time_s','capture_ns','sensor_count','sensor_roster','camera_sha256','observation_sha256',
               'pose_xyz_rpy_ue','pose_xyz_enu','motion_ue','imu_quaternion','acceleration_flu_mps2','wheel_speed_mps','route_intent'}
READBACK = {'command_applied','actuator_readback','next_sensor'}
ACTUATOR = {'steer_rad','throttle','brake','gear'}
NO_COMMAND = {'kind':'none','id':None,'origin':'none','values':None,'applied_ns':None,'source_frame_id':None}


class TraceJournal:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.stream = self.path.open('xb',buffering=0)
        return self

    def __exit__(self, *exc):
        self.stream.close()

    def _append(self, event, frame, data):
        raw = json.dumps({'event':event,'frame':frame,'data':data},separators=(',', ':'),sort_keys=True,
                         allow_nan=False).encode()+b'\n'
        if len(raw)>MAX_ROW or self.stream.write(raw)!=len(raw):
            raise OSError('Incomplete driver evidence write')

    def capture(self, row):
        self._append('capture',row['frame_id'],{key:row[key] for key in OBSERVATION})

    def issued(self, row):
        data = {key:row[key] for key in ('command','actuator','status','dropped')}
        if 'fork_target' in row:
            data['fork_target']=row['fork_target']
        self._append('issued',row['frame_id'],data)

    def readback(self, row):
        self._append('readback',row['frame_id'],{key:row[key] for key in READBACK})

    def request_begin(self, frame_id, wire_sha256, opened_ns):
        self._append('request_begin',frame_id,{'wire_sha256':wire_sha256,'opened_ns':opened_ns})

    def request_end(self, frame_id, wire_sha256, received_ns, status, transport_status=None):
        self._append('request_end',frame_id,{'wire_sha256':wire_sha256,'received_ns':received_ns,
                                            'wire_status':status,'transport_status':transport_status})


@dataclass(frozen=True)
class JournalRecovery:
    rows: list[dict]
    torn_tail: bool


def recover_journal(path):
    rows, requests = [], {}
    with path.open('rb') as stream:
        for number in range(1,MAX_TICKS*5+2):
            raw=stream.readline(MAX_ROW+1)
            if not raw:
                return JournalRecovery(rows,False)
            if len(raw)>MAX_ROW or number>MAX_TICKS*5:
                raise ValueError('Oversized driver trace journal')
            if not raw.endswith(b'\n'):
                return JournalRecovery(rows,True)
            try:
                entry=json.loads(raw)
                if set(entry)!={'event','frame','data'} or type(entry['frame']) is not int or not isinstance(entry['data'],dict):
                    raise ValueError('Malformed driver trace event')
                _apply(rows,requests,entry['event'],entry['frame'],entry['data'])
            except (KeyError,TypeError,ValueError) as error:
                raise ValueError(f'Invalid driver trace event {number}: {error}') from error
    raise ValueError('Oversized driver trace journal')


def _apply(rows, requests, event, frame, data):
    if event=='capture':
        _capture(rows,frame,data)
        return
    if not 1<=frame<=len(rows):
        raise ValueError('Event has no captured frame')
    row=rows[frame-1]
    if event=='readback':
        _readback(rows,frame,row,data)
    elif event=='issued':
        if (frame!=len(rows) or 'actuator' in row or set(data)-{'command','actuator','status','dropped','fork_target'}
                or set(data['actuator'])!=ACTUATOR or data['command']['kind']=='none'
                or not _time(data['command']['applied_ns'],row['capture_ns'])):
            raise ValueError('Issued command not attached to the current frame')
        row.update(data)
    elif event=='request_begin':
        if (frame!=len(rows) or frame in requests or 'actuator' in row or not _sha(data['wire_sha256'])
                or not _time(data['opened_ns'],row['capture_ns'])):
            raise ValueError('Invalid request beginning')
        requests[frame]=data['opened_ns']
        row['wire_sha256']=data['wire_sha256']
    elif event=='request_end':
        if (frame not in requests or 'wire_exchange_ns' not in row or row['wire_exchange_ns'] is not None
                or row['wire_sha256']!=data['wire_sha256'] or not _time(data['received_ns'],requests[frame])):
            raise ValueError('Reply not attached to a pending request')
        row.update(wire_exchange_ns={'opened':requests[frame],'received':data['received_ns']},
                   wire_status=data['wire_status'],transport_status=data['transport_status'])
    else:
        raise ValueError('Unknown driver trace event')


def _capture(rows,frame,data):
    sim=data['sim_time_s']
    if (frame!=len(rows)+1 or frame>MAX_TICKS or set(data)!=OBSERVATION or data['frame_id']!=frame
            or type(sim) not in (int,float) or not isfinite(sim) or not isclose(sim,.05*frame,rel_tol=0.,abs_tol=1e-6)
            or not _time(data['capture_ns'],rows[-1]['capture_ns'] if rows else 0)
            or not _sha(data['observation_sha256']) or set(data['camera_sha256'])!=CAMERAS
            or not all(_sha(digest) for digest in data['camera_sha256'].values()) or data['sensor_count']!=9
            or (rows and ('actuator' not in rows[-1] or len(rows)>1 and 'next_sensor' not in rows[-2]))):
        raise ValueError('Nonconsecutive or incomplete camera capture')
    rows.append({**data,'command':dict(NO_COMMAND),'command_applied':False,'status':'captured_only',
                 'wire_sha256':None,'wire_exchange_ns':None,'transport_status':None,'dropped':False})


def _readback(rows,frame,row,data):
    if (frame!=len(rows)-1 or 'next_sensor' in row or 'actuator' not in row or set(data)!=READBACK
            or set(data['actuator_readback'])!=ACTUATOR or type(data['command_applied']) is not bool):
        raise ValueError('Readback does not follow an issued command')
    following=rows[frame]
    witness=data['next_sensor']
    if (witness['frame_id']!=following['frame_id'] or any(witness[k]!=following[k]
            for k in ('camera_sha256','pose_xyz_rpy_ue','pose_xyz_enu'))):
        raise ValueError('Readback does not belong to the next sensor receipt')
    row.update(data)


def _sha(digest):
    return isinstance(digest,str) and HASH.fullmatch(digest) is not None


def _time(value, earliest):
    return type(value) is int and value>=earliest
