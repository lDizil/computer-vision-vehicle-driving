from threading import Event
from time import monotonic,sleep
from types import SimpleNamespace

import numpy as np
import pytest

from hybrid_drive.contracts.motion import EgoMotion
from hybrid_drive.contracts.planning import Candidate,CandidateSet
from hybrid_drive.contracts.sensors import CameraSnapshot,SURROUND_ORDER,SurroundView
from hybrid_drive.contracts.trajectory import Pose2D,Trajectory
from hybrid_drive.experiments.live_hybrid import OutOfPlanningEnvelope
from hybrid_drive.experiments.live_timed_session import LiveObjectTimeSession
from hybrid_drive.fast.forecast_proposals import ForecastObject
from hybrid_drive.geometry.camera import CameraCalibration
from hybrid_drive.safety.arbiter import SlowDisposition
from hybrid_drive.safety.timed_contact import measure_timed_contacts
from hybrid_drive.safety.timed_veto import ground_timed_alternatives


def shot(stamp):
    pixels=np.zeros((8,8,3),np.uint8)
    views=tuple(SurroundView(direction,CameraCalibration(direction.value,8,8,np.eye(3),np.eye(4)),pixels)
                for direction in SURROUND_ORDER)
    return CameraSnapshot(f's{stamp}',stamp,np.eye(4),None,views,rig_id='test-rig')


class Worker:
    def __init__(self):
        self.started=Event()
        self.allowed=Event()
        self.fails=False
        self.bad_next_frame=False
        self.requests=[]

    def prepare_fast(self,_old,current):
        if self.bad_next_frame:
            raise OutOfPlanningEnvelope('outside')
        plan=CandidateSet(f'p-{current.snapshot_id}',current.snapshot_id,current.ref_time_us/1e6,Pose2D(0.,0.,0.),(
            Candidate('maintain',Trajectory([[x,0.,0.] for x in (3.,6.,9.,12.,15.)],.5)),
            Candidate('brake',Trajectory([[x,0.,0.] for x in (2.625,4.5,5.625,6.,6.)],.5)),
        ))
        return SimpleNamespace(plan=plan,current=current,motion=EgoMotion(6.,0.,0.,0.))

    def inspect(self,prepared,captured,request):
        self.requests.append(request)
        self.started.set()
        if not self.allowed.wait(timeout=3.):
            raise RuntimeError('Test worker still blocked')
        if self.fails:
            raise RuntimeError('Observer failed early')
        assert captured()[1].snapshot_id==request.plan.snapshot_id
        actor=ForecastObject('seen',(14.,0.,1.),(1.,2.,2.),0.,(0.,0.),.9)
        contacts=measure_timed_contacts(prepared.plan,(actor,))
        return ground_timed_alternatives(request,('maintain','brake'),('brake','maintain'),contacts,contacts,
                                         frozenset({'seen'}),frozenset())


@pytest.fixture
def session():
    worker=Worker()
    clock=[10.]
    active=LiveObjectTimeSession(worker,slow_budget_s=.5,clock=lambda:clock[0])
    yield active,worker,clock
    worker.allowed.set()
    active.close()


def advance(session,ref):
    before,current=shot(ref-500_000),shot(ref)
    return session.advance(before,current,before,current)


def wait_for_reply(session,stamp):
    end=monotonic()+2.
    while monotonic()<end:
        got=session.poll(now_sim_s=stamp)
        if got.worker_status!='pending':
            return got
        sleep(.002)
    raise AssertionError('The Slow future was not collected after it finished')


def test_live_fast_returns_while_slow_blocks_and_fresh_reply_only_changes_same_scene(session):
    active,worker,clock=session
    first=advance(active,1_000_000)
    assert first.arbitration.selection.candidate_id=='maintain' and first.worker_status=='pending'
    assert worker.started.wait(1.) and not worker.allowed.is_set()
    assert active.poll(now_sim_s=1.).arbitration.selection.candidate_id=='maintain'
    clock[0]=10.2
    worker.allowed.set()
    completed=wait_for_reply(active,1.)
    assert completed.arbitration.selection.candidate_id=='brake'
    assert completed.arbitration.slow.disposition is SlowDisposition.APPLIED
    clock[0]=10.51
    expired=active.poll(now_sim_s=1.)
    assert expired.arbitration.selection.candidate_id=='maintain'
    assert expired.arbitration.slow.disposition is SlowDisposition.DEADLINE_EXCEEDED


def test_forward_clock_cannot_revive_old_decision_by_rolling_back(session):
    active,worker,_=session
    advance(active,1_000_000)
    worker.allowed.set()
    assert wait_for_reply(active,1.).arbitration.selection.candidate_id=='brake'
    assert active.poll(now_sim_s=1.4).no_plan_reason=='new_observation_required'
    rolled_back=active.poll(now_sim_s=1.)
    assert rolled_back.arbitration is None and rolled_back.no_plan_reason=='stale_simulation_clock'
    with pytest.raises(ValueError,match='simulator advance'):
        advance(active,1_300_000)
    newer=advance(active,1_400_000)
    assert newer.arbitration.selection.candidate_id=='maintain'


def test_new_frame_is_fast_while_worker_busy_and_does_not_enqueue_stale_work(session):
    active,worker,_=session
    old=advance(active,1_000_000)
    assert worker.started.wait(1.)
    current=advance(active,1_500_000)
    assert current.worker_status=='skipped_worker_busy'
    assert current.plan.snapshot_id!=old.plan.snapshot_id
    worker.allowed.set()
    work=active._flight[1]
    work.result(timeout=2.)  # The test waits; production's poll never does.
    new_outcome=active.poll(now_sim_s=1.5)
    assert new_outcome.arbitration.selection.candidate_id=='maintain'
    assert new_outcome.arbitration.slow.disposition is SlowDisposition.NOT_REQUESTED
    assert len(worker.requests)==1
    active.advance(shot(1_500_000),shot(2_000_000),shot(1_500_000),shot(2_000_000))
    assert wait_for_reply(active,2.).arbitration.selection.candidate_id=='brake'


def test_finished_past_deadline_and_failed_worker_cannot_supply_control(session):
    active,worker,clock=session
    advance(active,1_000_000)
    assert worker.started.wait(1.)
    clock[0]=11.
    worker.allowed.set()
    late=wait_for_reply(active,1.)
    assert late.arbitration.slow.disposition is SlowDisposition.DEADLINE_EXCEEDED
    assert late.arbitration.selection.candidate_id=='maintain'
    worker.fails=True
    advance(active,1_500_000)
    failed=wait_for_reply(active,1.5)
    assert failed.worker_status=='worker_error' and failed.arbitration.selection.candidate_id=='maintain'


def test_outside_motion_envelope_does_not_reuse_the_previous_fast_plan(session):
    active,worker,_=session
    advance(active,1_000_000)
    worker.bad_next_frame=True
    absent=advance(active,1_500_000)
    assert absent.arbitration is None and absent.no_plan_reason=='outside_fast_envelope'
    assert active.poll(now_sim_s=1.5).arbitration is None
