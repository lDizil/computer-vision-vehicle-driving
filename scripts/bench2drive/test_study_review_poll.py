"""The independent tick never waits for a new plan or grants an old reply authority."""

from io import BytesIO
from pathlib import Path
import sys
from threading import Event
from time import monotonic,sleep

from carla_frame_supervisor import FrameSupervisor
from carla_wire import (ControlReply,ReviewPoll,lease_reply,read_study_request,write_observation,write_review_poll)
from paced_handover import _Actuator,_Exchange
from test_carla_live_worker import open_worker,packet
from test_study_policy import StudyFixture


def test_control_poll_roundtrip_never_reuploads_camera_data():
    p=packet(10)
    poll=ReviewPoll(p.stamp,p.sha256)
    stream=BytesIO()
    write_review_poll(stream,poll)
    assert stream.tell() < 200
    write_observation(stream,p)
    stream.seek(0)
    found=read_study_request(stream)
    assert found==poll
    assert read_study_request(stream).sha256==p.sha256
    assert read_study_request(stream) is None


class DelayedStudy(StudyFixture):
    def __init__(self):
        super().__init__()
        self.entered=Event()
        self.unblock=Event()

    def advise(self, ready, take, request):
        self.entered.set()
        if not self.unblock.wait(2.):
            raise TimeoutError('fixture was not released')
        return super().advise(ready,take,request)


def test_bound_poll_accepts_once_and_only_after_fresh_result():
    model=DelayedStudy()
    with open_worker(model,study_mode='C',study_review_poll=True,slow_budget_s=.8) as w:
        w.handle(packet())
        p=packet(11)
        immediate=w.handle(p)
        assert immediate.status=='candidate' and immediate.lease is None
        assert model.entered.wait(.3)
        current=ReviewPoll(p.stamp,p.sha256)
        wrong=ReviewPoll(p.stamp,'b'*64)
        try:
            assert w.poll(wrong).status=='review_rejected'
            assert w.poll(current).status=='review_pending'
        finally:
            model.unblock.set()
        until=monotonic()+.5
        while (revised:=w.poll(current)).status=='review_pending' and monotonic()<until:
            sleep(.002)
        assert revised.status=='candidate'
        assert revised.lease.fallback_control==immediate.control
        assert revised.control!=immediate.control
        assert w.poll(current).status=='review_rejected'


def test_new_capture_invalidates_slow_even_when_arrival_is_before_deadline():
    model=DelayedStudy()
    with open_worker(model,study_mode='C',study_review_poll=True,slow_budget_s=.8) as w:
        w.handle(packet())
        w.handle(packet(2))
        p=packet(11)
        w.handle(p)
        assert model.entered.wait(.3)
        try:
            w.handle(packet(12))
        finally:
            model.unblock.set()
        assert w.poll(ReviewPoll(p.stamp,p.sha256)).status=='review_rejected'


def test_does_not_transfer_an_inadmissible_c_d_proposal_to_full_hybrid():
    with open_worker(StudyFixture(),study_mode='D',study_review_poll=True,slow_budget_s=.8) as w:
        w.handle(packet())
        p=packet(11)
        w.handle(p)
        poll=ReviewPoll(p.stamp,p.sha256)
        until=monotonic()+.5
        while (revised:=w.poll(poll)).status=='review_pending' and monotonic()<until:
            sleep(.002)
        assert revised.status=='review_rejected'
        assert w.last_review_trace['safety_veto']=='no_grounded_switch'


def test_actuator_rejects_late_foreign_or_reissued_slow_without_coverage_extension():
    from dataclasses import replace
    from carla_wire import FrameStamp

    raw=packet(11)
    p=replace(raw,navigation=replace(raw.navigation,stamp=FrameStamp(raw.stamp.session,11,550_000)))
    start=10.
    ctl=ControlReply(p.stamp,p.sha256,'candidate',(0.,.1,0.))
    alternate=ControlReply(p.stamp,p.sha256,'candidate',(0.,0.,.2))
    state={'pose_xyz_rpy_ue':p.navigation.pose_xyz_rpy_ue, 'motion_ue':p.navigation.motion_ue}
    exposure={'session':p.stamp.session,'frame':p.stamp.frame,'sim_us':p.stamp.sim_us,'source_sha256':p.sha256,**state}
    received=_Exchange(p.stamp.frame,start+.07,exposure,ctl)
    actuator=_Actuator(p.stamp.frame,start,.05)
    assert actuator.admit(received,session=p.stamp.session,newest_frame=p.stamp.frame,frame=p.stamp.frame+2,
                          tick_wall_s=start+.1,issue_wall_s=start+.1,deadline_wall_s=start+.5)=='accepted'
    revise=lease_reply(alternate,ctl,expires_s=start+.30)
    assert not actuator.admit_review(revise,newest_frame=p.stamp.frame+10,frame=p.stamp.frame+4,
                                     issued_s=start+.2,source_deadline=start+.5,state=state)
    assert not actuator.admit_review(revise,newest_frame=p.stamp.frame,frame=p.stamp.frame+6,
                                     issued_s=start+.31,source_deadline=start+.5,state=state)
    wrong=lease_reply(alternate,ControlReply(p.stamp,p.sha256,'candidate',(0.,.2,0.)),expires_s=start+.3)
    assert not actuator.admit_review(wrong,newest_frame=p.stamp.frame,frame=p.stamp.frame+4,
                                     issued_s=start+.2,source_deadline=start+.5,state=state)
    assert actuator.admit_review(revise,newest_frame=p.stamp.frame,frame=p.stamp.frame+4,
                                 issued_s=start+.2,source_deadline=start+.5,state=state)
    assert actuator.command(p.stamp.frame+4,start+.2)['source']=='new_slow_revision'
    assert not actuator.admit_review(revise,newest_frame=p.stamp.frame,frame=p.stamp.frame+5,
                                     issued_s=start+.25,source_deadline=start+.5,state=state)
    assert actuator.command(p.stamp.frame+6,start+.30)['control']==ctl.control
    assert actuator.command(p.stamp.frame+10,start+.5)['source']=='review_expired_fast_fallback'
    assert actuator.command(p.stamp.frame+12,start+.605)['source']=='watchdog_brake'


def test_stdin_supervisor_uses_distinct_poll_request_in_one_process():
    source=Path(__file__).resolve().parent
    argv=[sys.executable,'-u','-c',"""
import sys
from carla_wire import ControlReply,ReviewPoll,lease_reply,read_study_request,write_reply
while (p:=read_study_request(sys.stdin.buffer)) is not None:
    if isinstance(p,ReviewPoll):
        fast=ControlReply(p.stamp,p.source_sha256,'candidate',(0.,.1,0.))
        slow=ControlReply(p.stamp,p.source_sha256,'candidate',(0.,0.,.1))
        from time import monotonic
        r=lease_reply(slow,fast,expires_s=monotonic()+.5)
    else:
        r=ControlReply(p.stamp,p.sha256,'candidate',(0.,.1,0.))
    write_reply(sys.stdout.buffer,r)
    sys.stdout.buffer.flush()
"""]
    with FrameSupervisor(argv,cwd=str(source)) as s:
        p=packet(11)
        assert s.exchange(p,deadline_s=monotonic()+2.).status=='candidate'
        assert s.poll_review(ReviewPoll(p.stamp,'0'*64),deadline_s=monotonic()+.3).status=='stale_frame'
        same=s.poll_review(ReviewPoll(p.stamp,p.sha256),deadline_s=monotonic()+.3)
        assert same.lease is not None and same.control==(0.,0.,.1)
        assert s.exchange(packet(12),deadline_s=monotonic()+2.).status=='candidate'
        assert s.poll_review(ReviewPoll(p.stamp,p.sha256),deadline_s=monotonic()+.3).status=='stale_frame'


def test_pose_gate_rejects_motion_drift_and_propulsive_changes():
    from paced_handover import _Accepted,_bounded_reaction

    packet_=packet(4)
    fast=ControlReply(packet_.stamp,packet_.sha256,'candidate',(0.,.2,0.))
    conservative=ControlReply(packet_.stamp,packet_.sha256,'candidate',(0.,0.,.1))
    stronger=ControlReply(packet_.stamp,packet_.sha256,'candidate',(0.,.3,0.))
    state={'pose_xyz_rpy_ue':packet_.navigation.pose_xyz_rpy_ue,'motion_ue':packet_.navigation.motion_ue}
    active=_Accepted(fast,4,9.,False,False,source_pose=state['pose_xyz_rpy_ue'],source_motion=state['motion_ue'])
    assert _bounded_reaction(active,conservative,state)
    assert not _bounded_reaction(active,stronger,state)
    assert not _bounded_reaction(active,conservative,state|{'pose_xyz_rpy_ue':(2.,0.,0.,0.,0.,0.)})
    assert not _bounded_reaction(active,conservative,state|{'motion_ue':(7.,0.,0.,0.)})


def test_full_hybrid_authorizes_a_supported_fresh_slow_nomination():
    from dataclasses import replace
    from types import SimpleNamespace
    from hybrid_drive.safety.timed_contact import measure_timed_contacts
    from hybrid_drive.safety.timed_veto import ground_timed_alternatives

    class Supported(StudyFixture):
        def advise(self, ready, take, request):
            advice=super().advise(ready,take,request)
            observed=measure_timed_contacts(ready.plan,ready.forecast.scene.boxes)
            support=SimpleNamespace(ground=lambda req, ids, order:
                        ground_timed_alternatives(req,ids,order,observed,observed,frozenset(observed.actor_ids),frozenset()))
            return replace(advice,observation=support)

    with open_worker(Supported(),study_mode='D',study_review_poll=True,slow_budget_s=.8) as w:
        w.handle(packet())
        p=packet(11)
        immediate=w.handle(p)
        poll=ReviewPoll(p.stamp,p.sha256)
        until=monotonic()+.5
        while (revised:=w.poll(poll)).status=='review_pending' and monotonic()<until:
            sleep(.002)
        assert revised.status=='candidate' and revised.lease.fallback_control==immediate.control
        assert revised.control[2]>immediate.control[2]
        assert w.last_review_trace['safety_veto']=='applied'
        approved, = w.last_review_trace['veto_alternatives']
        pair, = approved['comparisons']
        improvement = pair['independent']['removed'] or pair['independent']['increased_gap']
        assert improvement['actor_id']=='fast'
        assert improvement['alternative_gap_m'] > improvement['before_gap_m']


def test_smart_trigger_busy_contact_does_not_move_visibility_deadline(monkeypatch):
    from study import policy
    model = DelayedStudy()
    risk = policy.TriggerEvidence(None, 1, 2)
    evidence = iter((risk, policy.TriggerEvidence(0., 1, 2), risk, risk, risk, risk))
    monkeypatch.setattr(policy, 'trigger_evidence', lambda *_: next(evidence))
    with open_worker(model, study_mode='D', study_review_poll=True, slow_budget_s=.8) as w:
        for i in range(1, 7):
            w.handle(packet(i))
        w.handle(packet(11))
        assert model.entered.wait(.3)
        try:
            w.handle(packet(12))
            assert w.last_frame_trace['trigger'] == 'busy'
        finally:
            model.unblock.set()
        w._session._flight.result(timeout=2.)
        for i in range(13, 16):
            w.handle(packet(i))
            assert w.last_frame_trace['trigger'] == 'visibility_cooldown'
        w.handle(packet(16))
        assert w.last_frame_trace['trigger'] == 'launched'
