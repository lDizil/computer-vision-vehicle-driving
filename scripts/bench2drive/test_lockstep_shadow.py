import json

import pytest

from lockstep_shadow import bind_trace, run


def attempted():
    reply = {'session':'locked','frame':10,'sim_us':500_000,'source_sha256':'1'*64,
             'status':'candidate','control':(0.,0.,0.)}
    emitted = dict(reply,mode='forward-surface-lab',control=(0.,0.,.1),
                   lease={'status':'candidate','control':reply['control']})
    trace = {'reply':reply,'retired_reason':None}
    return trace,emitted


def test_offline_trace_proof_distinguishes_receiver_fallback(tmp_path):
    row,emitted=attempted()
    log=tmp_path/'worker.log'
    log.write_text('MV_FRAME_TRACE '+json.dumps(emitted))
    bind_trace([row],log,'forward-surface-lab')
    assert row['worker']['receiver_used_fallback'] is True
    assert tuple(row['worker']['control'])!=row['reply']['control']


@pytest.mark.parametrize('bad',('foreign-capture','unissued-command'))
def test_driver_cannot_claim_a_control_without_same_frame_model_receipt(tmp_path,bad):
    row,emitted=attempted()
    if bad == 'foreign-capture':
        emitted['source_sha256']='2'*64
    else:
        del emitted['lease']
    log=tmp_path/'worker.log'
    log.write_text('MV_FRAME_TRACE '+json.dumps(emitted))
    with pytest.raises(ValueError):
        bind_trace([row],log,'forward-surface-lab')


def test_controlled_crossing_shift_never_changes_no_exit_branch():
    with pytest.raises(ValueError,match='no crossing time'):
        run('occluded-hold','fast',0.,None,None,None,exit_shift_ticks=10)
    with pytest.raises(ValueError,match='one observation interval'):
        run('occluded-exit','fast',0.,None,None,None,exit_shift_ticks=11)
