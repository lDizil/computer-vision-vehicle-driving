import json
import subprocess
import sys

import pytest

from scripts.webots.controllers.mv_driver.trace_journal import CAMERAS, TraceJournal, recover_journal
from scripts.webots.controllers.mv_referee.mv_referee import _seal_driver_trace


def capture(frame):
    return {'frame_id':frame,'sim_time_s':frame*.05,'capture_ns':frame*100,
            'sensor_count':9,'sensor_roster':sorted(CAMERAS)+['MV_GPS','MV_IMU','MV_ACCEL'],
            'camera_sha256':dict.fromkeys(CAMERAS,'a'*64),'observation_sha256':'b'*64,
            'pose_xyz_rpy_ue':[0]*6,'pose_xyz_enu':[0]*3,'motion_ue':[0]*4,'imu_quaternion':[0,0,0,1],
            'acceleration_flu_mps2':[0]*3,'wheel_speed_mps':0,'route_intent':[0]*4}


def issued(row):
    return {**row,'actuator':{'steer_rad':0.,'gear':1,'throttle':.2,'brake':0.},'status':'candidate','dropped':False,
            'command':{'kind':'new_plan','id':'frame 1','origin':'fast','values':[.2,0.,0.],
                       'applied_ns':190,'source_frame_id':1}}


def write_prefix(path, *, on_terminal=lambda:None):
    first, following=capture(1),capture(2)
    with TraceJournal(path) as journal:
        journal.capture(first)
        journal.request_begin(1,'c'*64,150)
        journal.request_end(1,'c'*64,170,'candidate')
        issued_row=issued(first)
        journal.issued(issued_row)
        journal.capture(following)
        journal.readback({**issued_row,'command_applied':True,'actuator_readback':issued_row['actuator'],
                          'next_sensor':{k:following[k] for k in ('frame_id','camera_sha256','pose_xyz_rpy_ue','pose_xyz_enu')}})
        journal.request_begin(2,'d'*64,220)
        on_terminal()


def test_terminal_capture_survives_driver_kill_before_worker_reply(tmp_path):
    child=subprocess.Popen([sys.executable,'-B','-c',
        'from pathlib import Path; import sys,time; '
        'from tools.webots.headless.test_headless_trace_journal import write_prefix; '
        'write_prefix(Path(sys.argv[1]),on_terminal=lambda: (print("terminal captured",flush=True),time.sleep(60)))',
        str(tmp_path/'driver-events.jsonl')],stdout=subprocess.PIPE,text=True)
    try:
        assert child.stdout.readline().strip()=='terminal captured'
    finally:
        child.kill()
        child.wait(timeout=5)
        child.stdout.close()
    _seal_driver_trace(tmp_path,2,wait_s=0.)
    first,last=[json.loads(line) for line in (tmp_path/'trace.jsonl').read_text().splitlines()]
    assert first['command_applied'] and first['wire_exchange_ns']=={'opened':150,'received':170}
    assert first['next_sensor']['frame_id']==last['frame_id']==2
    assert last['status']=='terminal_capture' and not last['command_applied']
    assert last['command']['kind']=='none' and last['wire_sha256'] is None


def test_torn_tail_is_not_a_command_and_corrupt_middle_is_refused(tmp_path):
    path=tmp_path/'driver-events.jsonl'
    write_prefix(path)
    with path.open('ab') as stream:
        stream.write(b'{"event":"iss')
    report=recover_journal(path)
    assert report.torn_tail and report.rows[-1]['command_applied'] is False
    with path.open('ab') as stream:
        stream.write(b'\n')
    with pytest.raises(ValueError,match='Invalid driver trace event'):
        recover_journal(path)


def test_referee_refuses_to_make_up_missing_penultimate_evidence(tmp_path):
    with TraceJournal(tmp_path/'driver-events.jsonl') as journal:
        first=capture(1)
        journal.capture(first)
        journal.issued(issued(first))
        journal.capture(capture(2))
    with pytest.raises(ValueError,match='previous control readback'):
        _seal_driver_trace(tmp_path,2,wait_s=0.)
    assert not (tmp_path/'trace.jsonl').exists()
