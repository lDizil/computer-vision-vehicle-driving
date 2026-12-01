from io import BytesIO
import sys
from time import monotonic

import pytest

from carla_frame_supervisor import FrameSupervisor
from carla_wire import ControlReply, FrameStamp, lease_reply, read_reply, resolve_reply, write_reply
from test_carla_live_worker import open_worker, packet, ScriptedHybrid


def test_permission_is_bound_to_one_observation_and_kept_until_actuation():
    stamp=FrameStamp('lease-clock',50,2_500_000)
    primary=ControlReply(stamp,'a'*64,'candidate',(0.,0.,.5))
    fast=ControlReply(stamp,'a'*64,'candidate',(0.,0.,0.))
    out=lease_reply(primary,fast,expires_s=1.5)
    wire=BytesIO()
    write_reply(wire,out)
    bytes_=wire.getvalue()
    arrived=read_reply(BytesIO(bytes_))
    assert arrived==out
    assert resolve_reply(stamp,'a'*64,arrived,received_s=1.4,deadline_s=2.)==out
    assert resolve_reply(stamp,'a'*64,arrived,received_s=1.5,deadline_s=2.)==fast
    assert resolve_reply(stamp,'a'*64,arrived,received_s=2.1,deadline_s=2.).status=='deadline_expired'
    assert resolve_reply(stamp,'b'*64,arrived,received_s=1.2,deadline_s=2.).status=='stale_frame'
    with pytest.raises(ValueError,match='same current observation'):
        lease_reply(primary,ControlReply(stamp,'b'*64,'candidate',(0.,0.,0.)),expires_s=1.5)
    mutated=bytes_.replace(b'"expires_s":1.5',b'"expires_s":9.5')
    assert mutated!=bytes_
    with pytest.raises(ValueError,match='SHA-256'):
        read_reply(BytesIO(mutated))


def test_a_valid_but_late_wire_permission_never_replaces_fast():
    # Delay only the worker's write, after its local decision clock.
    code="""
import sys
from time import monotonic, sleep
from carla_wire import ControlReply, lease_reply, read_observation, write_reply
p=read_observation(sys.stdin.buffer)
slow=ControlReply(p.stamp,p.sha256,'candidate',(0.,0.,.5))
fast=ControlReply(p.stamp,p.sha256,'candidate',(0.,0.,0.))
reply=lease_reply(slow,fast,expires_s=monotonic()+.05)
sleep(.12)
write_reply(sys.stdout.buffer,reply)
sys.stdout.buffer.flush()
sys.stdin.buffer.read(1)
"""
    p=packet()
    with FrameSupervisor([sys.executable,'-B','-u','-c',code]) as worker:
        arrived=worker.exchange(p,deadline_s=monotonic()+1.5)
        assert arrived.stamp==p.stamp and arrived.source_sha256==p.sha256
        assert arrived.status=='candidate' and arrived.control==(0.,0.,0.)
        assert arrived.lease is None and worker.retired_reason is None


def test_all_blocked_is_also_a_freshness_limited_slow_outcome():
    with open_worker(ScriptedHybrid('blocked'),same_frame_wait_s=.3,paused_simulator=True) as worker:
        worker.handle(packet())
        now=packet(11)
        answer=worker.handle(now)
        assert answer.status=='inadmissible' and answer.lease is not None
        late=answer.lease.expires_s
        fallback=resolve_reply(now.stamp,now.sha256,answer,received_s=late,deadline_s=late+1.)
        assert fallback.status=='candidate' and fallback.control==(0.,0.,0.)
