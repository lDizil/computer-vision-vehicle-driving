"""Adaptive recheck and no reuse of prior advice or controls."""
from concurrent.futures import Future
from types import SimpleNamespace
import pytest

from carla_steering import SimulatorLongitudinalProfile
from carla_wire import FrameStamp
from study import policy
from study.adaptive_trigger import Schedule
from test_carla_live_worker import open_worker, packet
from test_study_policy import StudyFixture

RISK = policy.TriggerEvidence(None, 1, 2)
CLEAR = policy.TriggerEvidence(None, 0, 4)
GAS = (0., .4, 0.)
BRAKE = (0., 0., .18)


def step(state, i, evidence=RISK, control=GAS, *, answer=None, busy=False, session='test'):
    stamp = FrameStamp(session, i, 50_000 * i)
    state, check = state.observe(stamp, evidence, control)
    if check.reason and not busy:
        state = state.submitted(check)
        if answer is not None:
            state = state.answered(stamp, answer)
    return state, check.reason


def test_exact_twenty_points_advance_without_delaying_regular_call():
    state, reason = step(Schedule(), 1)
    assert reason == 'visibility'
    state, reason = step(state, 2, policy.TriggerEvidence(None, 69, 100))
    assert reason is None
    state, reason = step(state, 3, policy.TriggerEvidence(None, 7, 10))
    assert reason == 'visibility_worsened'
    for i in [4,5]:
        state, reason = step(state, i, policy.TriggerEvidence(None, 7, 10))
        assert reason is None
    assert step(state, 6)[1] == 'visibility'


def test_admission_failure_retries_a_persistent_pedal_conflict_only():
    state, _ = step(Schedule(), 10, control=BRAKE)
    state, why = step(state, 11, busy=True)
    assert why == 'fast_brake_to_gas'
    assert step(state, 12, CLEAR)[1] is None
    state, why = step(state, 12)
    assert why == 'fast_brake_to_gas'
    assert step(state, 13)[1] is None


def test_fresh_brake_is_a_reason_not_a_reusable_command():
    state, _ = step(Schedule(), 1, answer=True)
    assert step(state, 2, CLEAR, control=BRAKE)[1] is None
    assert step(state, 2, CLEAR)[1] == 'gas_after_slow_brake'
    assert step(state, 2, CLEAR, session='other')[1] is None
    assert step(state, 3, CLEAR)[1] is None
    for i in range(2, 6):
        state, why = step(state, i, CLEAR, busy=True)
        assert why == 'gas_after_slow_brake'
    assert step(state, 6, CLEAR)[1] is None
    with pytest.raises(ValueError):
        state.answered(FrameStamp('test', 1, 50_000), True)


def test_later_negative_feedback_releases_and_contact_always_wins():
    state, _ = step(Schedule(), 11, answer=True)
    assert step(state, 12, policy.TriggerEvidence(0., 9, 10))[1] == 'contact'
    state, why = step(state, 12, answer=False)
    assert why == 'gas_after_slow_brake'
    assert step(state, 13)[1] is None


@pytest.mark.parametrize('mode', ['C', 'D'])
def test_new_review_uses_raw_proposal_even_if_veto_kept_fast(mode):
    pedals = SimulatorLongitudinalProfile((0., 3., 8.), (0., .3, .4), .6, .65, .18, .45, .05)
    model = StudyFixture()
    with open_worker(model, study_mode=mode, longitudinal_profile=pedals,
                     same_frame_wait_s=.2, paused_simulator=True) as w:
        w.handle(packet(1))
        w.handle(packet(2))
        first = w.handle(packet(11))
        req = w.last_frame_trace['slow_request_id']
        assert w.last_frame_trace['proposed_brake']
        assert w.last_frame_trace['trigger_reason']=='visibility'
        assert (first.control[2]>0)==(mode=='C')
        second = w.handle(packet(12))
        trace=w.last_frame_trace
        assert model.slow_calls==2 and trace['trigger_reason']=='gas_after_slow_brake'
        assert trace['slow_request_id']!=req and second.stamp.frame==first.stamp.frame+1
        assert trace['fast_preview'][1]>0 and (second.control[2]>0)==(mode=='C')


def test_expiring_during_review_cannot_install_new_advice(monkeypatch):
    stamp=FrameStamp('test', 1, 50_000)
    instance=policy.StudyPolicy(None, 'C', 1.)
    state, _ = step(Schedule(), 1)
    instance._schedule=state
    original=SimpleNamespace(selection=SimpleNamespace(candidate_id='fast'))
    fast=policy.LiveFrameDecision(None,original,'fast_only')
    request=SimpleNamespace(deadline_monotonic_s=1.,request_id='req')
    advice=SimpleNamespace(request=request, eligible=('fast','slow'), proposed='slow',
        unguarded=lambda:SimpleNamespace(explanation='',status=SimpleNamespace(value='ok'),preferred_candidate_id='slow'))
    future=Future()
    future.set_result((advice,0.,.9,None))
    review=policy._Review(SimpleNamespace(plan=None),fast,request,future,stamp,False)
    monkeypatch.setattr(instance,'_preview',lambda *args:BRAKE)
    ticks=iter([.91,.92,1.])
    monkeypatch.setattr(policy,'monotonic',lambda:next(ticks))
    try:
        assert instance._read_review(review,0.,{}).worker_status=='slow_reply_expired'
        assert instance._schedule.advice_brake_us is None
    finally:
        instance.close()
