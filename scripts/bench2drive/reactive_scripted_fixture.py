"""Preset trajectory double for wire smoke, with no scene input beyond worker snapshots."""
from math import atan2

from hybrid_drive.contracts.planning import Candidate, CandidateSet
from hybrid_drive.contracts.trajectory import Pose2D, Trajectory
from hybrid_drive.experiments.live_hybrid import OutOfPlanningEnvelope
from hybrid_drive.experiments.object_time_hybrid import ObjectTimeHybrid, PreparedObjectTime
from hybrid_drive.safety.timed_contact import measure_timed_contacts
from hybrid_drive.safety.timed_veto import ground_timed_alternatives


class _Scripted(ObjectTimeHybrid):
    def __init__(self, mode):
        super().__init__(None, None, None, None, None)
        self._mode = mode

    def prepare_fast(self, previous, current):
        assert current.ref_time_us - previous.ref_time_us == 500_000
        assert tuple((v.calibration.width, v.calibration.height) for v in current.views) == ((384, 216),) * 6
        if self._mode == "stop":
            raise OutOfPlanningEnvelope("test-only fail-closed control")
        interval = .5
        now = current.ref_time_us / 1e6
        if self._mode == "advance":
            acceleration = {0.5: -2.75, 1.: .5}.get(now, 2.)
        else:
            acceleration = {0.5: -4., 1.: -3., 1.5: 0.}.get(now, 1.5)
        v = current.motion.vx_mps
        times = tuple(min(i * interval, v / -acceleration) if acceleration < 0. else i * interval
                      for i in range(1, 6))
        poses = tuple((v * t + .5 * acceleration * t**2, 0., 0.) for t in times)
        pose = current.ego_to_world
        reference = Pose2D(float(pose[0, 3]), float(pose[1, 3]), atan2(pose[1, 0], pose[0, 0]))
        plan = CandidateSet(f"reactive-fixture-{current.snapshot_id}", current.snapshot_id, now, reference,
                            (Candidate("one-scripted-trajectory", Trajectory(poses, interval)),))
        return PreparedObjectTime(previous, current, None, 0, None, plan, current.motion)

    def inspect(self, prepared, independent_pair, request):
        before, now = independent_pair()
        assert (prepared.previous.snapshot_id, request.plan.snapshot_id) == (before.snapshot_id, now.snapshot_id)
        assert tuple((v.calibration.width, v.calibration.height) for v in now.views) == ((1600, 900),) * 6
        ids = tuple(candidate.candidate_id for candidate in request.plan.candidates)
        contacts = measure_timed_contacts(request.plan, ())
        return ground_timed_alternatives(request, ids, ids, contacts, contacts, frozenset(), frozenset())


def advance():
    return _Scripted("advance")


def yield_then_resume():
    return _Scripted("yield_then_resume")


def stop():
    return _Scripted("stop")
