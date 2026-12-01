import unittest

from carla_wire import ControlReply, FrameStamp, lease_reply
from paced_handover import _Actuator, _Exchange, _PacedWorld, _drive, compare_paced_effect
from reactive_wire_world import _describe


_SESSION = 'paced.test'
_FAST = (0., .4, 0.)
_SLOW = (0., 0., .5)


def _result(frame, ready, control=_FAST, *, expires=None, foreign=False):
    stamp = FrameStamp(_SESSION, frame, frame * 50_000)
    digest = f'{frame:064x}'
    bound_stamp = FrameStamp(_SESSION, frame + 1, (frame + 1) * 50_000) if foreign else stamp
    reply = ControlReply(bound_stamp, digest, 'candidate', control)
    if expires is not None:
        reply = lease_reply(reply, ControlReply(bound_stamp, digest, 'candidate', _FAST), expires_s=expires)
    return _Exchange(frame, ready, {'session': stamp.session, 'frame': stamp.frame, 'sim_us': stamp.sim_us,
                                   'source_sha256': digest}, reply)


class _Clock:
    def __init__(self):
        self.wall_s = 100.

    def now(self):
        return self.wall_s

    def sleep(self, duration):
        self.wall_s += duration


class _Plant:
    _session = _SESSION

    def __init__(self, clock, terminal_frame):
        self.clock = clock
        self.ticks = 10
        self.terminal_frame = terminal_frame
        self.applied = []

    @property
    def termination(self):
        return 'time_limit' if self.ticks == self.terminal_frame else None

    def freeze_capture(self):
        return self.ticks

    def state(self):
        return {'tick': self.ticks}

    def advance_one(self, control):
        self.applied.append((self.ticks, self.clock.now(), control))
        self.ticks += 1


class _ScriptedLink:
    retired = False

    def __init__(self, clock, delays):
        self.clock = clock
        self.delays = delays
        self.request = None
        self.drained = False

    @property
    def busy(self):
        return self.request is not None

    def submit(self, frame, due, deadline):
        if self.busy:
            raise AssertionError('The fixture refuses a queued request')
        self.request = _result(frame, due + self.delays[frame])

    def take(self, *, after_terminal=False):
        value = self.request
        if value is None or (not after_terminal and value.ready_wall_s > self.clock.now()):
            return None
        if after_terminal:
            self.clock.wall_s = max(self.clock.now(), value.ready_wall_s)
            self.drained = True
        self.request = None
        return value


class _ControlBinding(unittest.TestCase):
    def _admit(self, actuator, result, *, frame, issue, newest=10, tick=None):
        return actuator.admit(result, session=_SESSION, newest_frame=newest, frame=frame,
                              tick_wall_s=issue if tick is None else tick, issue_wall_s=issue,
                              deadline_wall_s=100. + .05 * newest)

    def test_expired_before_first_issue_uses_fast_and_cannot_reacquire_primary(self):
        actuator = _Actuator(10, 100., .05)
        reply = _result(10, 100.11, _SLOW, expires=100.14)
        self.assertEqual(self._admit(actuator, reply, frame=13, issue=100.15), 'accepted')
        choice = actuator.command(13, 100.15)
        self.assertEqual(choice['control'], _FAST)
        self.assertTrue(choice['lease_fallback'])
        self.assertFalse(choice['leased_primary'])
        self.assertEqual(actuator.command(22, 100.60)['control'], _FAST)
        self.assertEqual(actuator.command(23, 100.65)['source'], 'watchdog_brake')

    def test_valid_primary_latches_once_and_has_separate_world_and_wall_hold_limits(self):
        actuator = _Actuator(10, 100., .05)
        reply = _result(10, 100.11, _SLOW, expires=100.18)
        self.assertEqual(self._admit(actuator, reply, frame=13, issue=100.15), 'accepted')
        self.assertTrue(actuator.command(13, 100.15)['leased_primary'])
        retained = actuator.command(14, 100.20)
        self.assertEqual((retained['source'], retained['control']), ('retained_bound_reply', _SLOW))
        self.assertEqual(actuator.command(23, 100.64)['source'], 'watchdog_brake')
        self.assertEqual(actuator.command(20, 100.66)['source'], 'watchdog_brake')

    def test_receipt_not_usable_before_its_nominal_tick_even_when_host_is_behind(self):
        actuator = _Actuator(10, 100., .05)
        reply = _result(10, 100.125)
        self.assertEqual(self._admit(actuator, reply, frame=12, tick=100.10, issue=100.13), 'not_ready_at_tick')
        self.assertEqual(actuator.command(12, 100.13)['source'], 'handover_coast')
        self.assertEqual(self._admit(actuator, reply, frame=13, tick=100.15, issue=100.16), 'accepted')

    def test_foreign_and_late_receipts_cannot_install_or_replace(self):
        actuator = _Actuator(10, 100., .05)
        foreign = _result(10, 100.1, foreign=True)
        self.assertEqual(self._admit(actuator, foreign, frame=12, issue=100.1), 'stale_frame')
        self.assertEqual(self._admit(actuator, _result(10, 100.1), frame=12, issue=100.5), 'replaced_or_late')
        self.assertEqual(self._admit(actuator, _result(10, 100.1), newest=20, frame=20, issue=100.5),
                         'replaced_or_late')
        self.assertEqual(actuator.command(20, 100.5)['source'], 'watchdog_brake')


class _PacemakerTest(unittest.TestCase):
    def test_plant_advances_while_reply_is_blocked_then_drops_it_without_backlog(self):
        clock = _Clock()
        link = _ScriptedLink(clock, {10: .65, 30: .09, 40: .49})
        plant = _Plant(clock, 44)
        captures, trace, elapsed = _drive(plant, link, wall_rate=1., clock=clock.now, sleeper=clock.sleep)
        rows = {r['frame']: r for r in captures}
        self.assertEqual(rows[10]['admission'], 'replaced_or_late')
        self.assertEqual(rows[20]['dispatch'], 'worker_or_render_busy')
        self.assertEqual(rows[30]['admission_checked_frame'], 32)
        self.assertEqual(rows[40]['admission'], 'episode_already_terminal')
        self.assertTrue(link.drained)
        self.assertAlmostEqual(elapsed, 1.65, places=8)
        self.assertAlmostEqual(clock.now(), 101.99, places=8)
        for i, (frame, issued, _control) in enumerate(plant.applied):
            self.assertEqual(frame, 10 + i)
            self.assertAlmostEqual(issued, 100. + i * .05, places=8)
        statuses = {r['frame']: r['applied'] for r in trace}
        self.assertEqual(statuses[19]['source'], 'handover_coast')
        self.assertEqual(statuses[20]['source'], 'watchdog_brake')
        self.assertEqual(statuses[32]['source'], 'new_bound_reply')
        self.assertEqual(statuses[41]['source'], 'retained_bound_reply')
        self.assertEqual(statuses[42]['source'], 'watchdog_brake')
        self.assertEqual({r['applied']['source_frame'] for r in trace}, {None, 30})

    def test_one_tick_physics_keeps_real_six_camera_closure(self):
        rows = []
        for control in (_FAST, _SLOW):
            plant = _PacedWorld('clear-exit', session=_SESSION, camera_profile='near_stereo')
            shared = _describe(plant.observe())
            captured = plant.freeze_capture()
            before = plant.state()
            for _ in range(10):
                plant.advance_one(control)
            after = plant.state()
            fresh = _describe(plant.observe())
            self.assertEqual(_describe(captured.observe()), shared)
            self.assertEqual(fresh['frame'], 10)
            rows.append({'branch': 'clear-exit', 'config': {}, 'prehistory_camera': shared, 'handover': before,
                         'captures': [dict(frame=0, observation=shared), dict(frame=10, observation=fresh)],
                         'ticks': [dict(frame=0, sim_us=0, before=before, after=after,
                                        applied=dict(control=control))]})
        evidence = compare_paced_effect(*rows)
        self.assertTrue(evidence['control_effect_proved'])
        self.assertEqual(evidence['later_common_capture_frame'], 10)
        self.assertEqual(len(evidence['changed_cameras']), 6)


if __name__ == '__main__':
    unittest.main()
