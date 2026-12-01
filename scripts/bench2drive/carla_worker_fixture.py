"""Deterministic typed hybrid double for the stdio worker tests, not a model."""

from math import atan2
import os
import sys
from threading import Event
from time import sleep

from hybrid_drive.contracts.planning import Candidate, CandidateSet
from hybrid_drive.contracts.trajectory import Pose2D, Trajectory
from hybrid_drive.experiments.object_time_hybrid import ObjectTimeHybrid, PreparedObjectTime
from hybrid_drive.fast.forecast_proposals import ForecastObject
from hybrid_drive.safety.physical_track_agreement import match_observed_tracks
from hybrid_drive.safety.timed_contact import measure_timed_contacts
from hybrid_drive.safety.timed_veto import ground_timed_alternatives


class ScriptedHybrid(ObjectTimeHybrid):
    def __init__(self, mode='veto', *, wait_event=False, fast_delay=0.):
        super().__init__(None,None,None,None,None)
        self.mode = mode
        self.fast_delay = fast_delay
        self.allowed = Event()
        if not wait_event:
            self.allowed.set()
        self.slow_started = Event()
        self.slow_done = Event()
        self.captures = []
        self.fast_calls = []

    def prepare_fast(self, previous, current):
        self.fast_calls.append((previous.snapshot_id,current.snapshot_id))
        if self.fast_delay:
            sleep(self.fast_delay)
        assert current.ref_time_us-previous.ref_time_us == 500_000
        pose = current.ego_to_world
        candidates = []
        for name,accel in (('maintain',0.),('brake',-1.5)):
            times = (.5,1.,1.5,2.,2.5)
            poses = [(current.motion.vx_mps*t+accel*t*t/2.,0.,0.) for t in times]
            candidates.append(Candidate(name,Trajectory(poses,.5)))
        plan = CandidateSet('fixture-'+current.snapshot_id,current.snapshot_id,current.ref_time_us/1e6,
                            Pose2D(float(pose[0,3]),float(pose[1,3]),atan2(pose[1,0],pose[0,0])),tuple(candidates))
        return PreparedObjectTime(previous,current,None,0,None,plan,current.motion)

    def inspect(self, prepared, independent_pair, request):
        previous,current = independent_pair()
        assert previous.snapshot_id == prepared.previous.snapshot_id
        assert current.snapshot_id == request.plan.snapshot_id == prepared.current.snapshot_id
        assert previous.ref_time_us == prepared.previous.ref_time_us
        assert current.ref_time_us == prepared.current.ref_time_us
        assert current.views[0].calibration.width == 1600 and prepared.current.views[0].calibration.width == 384
        self.captures.append((previous.snapshot_id,current.snapshot_id))
        self.slow_started.set()
        try:
            if not self.allowed.wait(timeout=2.):
                raise RuntimeError('Test fixture event was not released')
            return self._audit(prepared,request)
        finally:
            self.slow_done.set()

    def _audit(self, prepared, request):
        lead = ('maintain','brake')
        # A visible independent actor beyond the brake path supports this one
        # synthetic alternative through the real sandboxed geometry audit.
        if self.mode == 'fail':
            raise RuntimeError('Fixture observation unavailable')
        if self.mode == 'unknown' or (self.mode == 'old_only' and not request.plan.snapshot_id.endswith('.1011')):
            empty = measure_timed_contacts(prepared.plan,())
            return ground_timed_alternatives(request,lead,lead[::-1],empty,empty,frozenset(),frozenset())
        if self.mode == 'blocked':
            fast = ForecastObject('fast', (8.,0.,.9),(1.,2.,1.8),0.,(0.,0.),.9)
            peer = ForecastObject('peer', (8.,0.,.9),(1.,2.,1.8),0.,(0.,0.),.9)
            shared, independent = (measure_timed_contacts(prepared.plan,(obj,)) for obj in (fast,peer))
            region = ('CAM_F0',(.3,.3,.7,.7))
            agreement = match_observed_tracks(shared,independent,(fast,),(peer,),{'fast':region},{'peer':region},
                                              snapshot=prepared.current)
            answer = ground_timed_alternatives(request,lead,lead[::-1],shared,independent,
                                              frozenset({'peer'}),frozenset(),agreement=agreement)
            assert answer.disposition=='no_supported_path'
            return answer
        agent = ForecastObject('witness',(15.,0.,.9),(1.,1.,1.8),0.,(0.,0.),.9)
        contacts = measure_timed_contacts(prepared.plan,(agent,))
        return ground_timed_alternatives(request,lead,lead[::-1],contacts,contacts,
                                        frozenset({'witness'}),frozenset())


def visible_veto_fixture():
    print('fixture model startup notice on Python stdout', flush=True)
    os.write(sys.stdout.fileno(),b'fixture native log on fd 1\n')
    return ScriptedHybrid()


def wrong_factory():
    return object()
