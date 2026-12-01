import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import carla_wire as wire
from carla_frame_supervisor import FrameSupervisor


HERE = Path(__file__).parent


def worker_args(mode, fixture='tiny', *rest):
    return [sys.executable, '-B', '-u', str(HERE / 'mock_frame_worker.py'), mode, fixture, *rest]


def packet(frame=150, session='supervisor.fixture'):
    stamp = wire.FrameStamp(session, frame, 50_000 * frame)
    nav = wire.NavFix(stamp, (0.,0.,0.,0.,0.,0.), (5.,0.,0.,0.))
    return wire.RawObservation(nav, (bytes(wire.CAMERA_BYTES),) * len(wire.CAMERA_NAMES))


class FrameSupervisorTest(unittest.TestCase):
    def setUp(self):
        miniature = patch.multiple(wire, CAMERA_BYTES=24, CAMERA_SHAPE=(2,3,4))
        miniature.start()
        self.addCleanup(miniature.stop)

    def test_partial_chunks_may_complete_and_next_request_is_independently_bound(self):
        with FrameSupervisor(worker_args('split_ok')) as supervisor:
            for frame in (150, 151):
                current = packet(frame)
                response = supervisor.exchange(current, deadline_s=monotonic()+1.)
                self.assertEqual((response.status, response.control), ('candidate', (0., .4, 0.)))
                self.assertEqual((response.stamp, response.source_sha256), (current.stamp, current.sha256))
                self.assertIsNone(supervisor.retired_reason)

    def test_preexpired_invalid_replayed_and_other_session_inputs_are_not_sent(self):
        with FrameSupervisor(worker_args('ok')) as supervisor:
            self.assertEqual(supervisor.exchange(packet(), deadline_s=monotonic()).status, 'deadline_expired')
            self.assertEqual(supervisor.exchange(packet(), deadline_s=float('nan')).status, 'invalid_timing')
            self.assertEqual(supervisor.exchange(packet(), deadline_s=monotonic()+1.).status, 'candidate')
            self.assertEqual(supervisor.exchange(packet(), deadline_s=monotonic()+1.).status, 'stale_frame')
            self.assertEqual(supervisor.exchange(packet(151,'other'), deadline_s=monotonic()+1.).status, 'stale_frame')
            self.assertIsNone(supervisor.retired_reason)
            self.assertEqual(supervisor.exchange(packet(151), deadline_s=monotonic()+1.).status, 'candidate')

    def test_stale_reply_poisoned_session_does_not_poison_other_worker(self):
        for mode in ('wrong_frame','wrong_digest'):
            with self.subTest(mode=mode), FrameSupervisor(worker_args(mode)) as supervisor:
                current = packet()
                response = supervisor.exchange(current, deadline_s=monotonic()+1.)
                self.assertEqual((response.status, response.control), ('stale_frame', (0.,0.,1.)))
                self.assertEqual((response.stamp, response.source_sha256), (current.stamp, current.sha256))
                self.assertEqual(supervisor.retired_reason, 'foreign_reply')
                next_packet = packet(151)
                dropped = supervisor.exchange(next_packet, deadline_s=monotonic()+1.)
                self.assertEqual((dropped.status, dropped.stamp), ('no_decision', next_packet.stamp))
        with FrameSupervisor(worker_args('ok')) as fresh:
            self.assertEqual(fresh.exchange(packet(152), deadline_s=monotonic()+1.).status, 'candidate')

    def test_truncated_oversized_checksum_and_unsolicited_tail_are_never_actions(self):
        for mode in ('truncated','oversized','surplus','bad_digest'):
            with self.subTest(mode=mode), FrameSupervisor(worker_args(mode)) as supervisor:
                response = supervisor.exchange(packet(), deadline_s=monotonic()+1.)
                self.assertEqual((response.status, response.control), ('no_decision', (0.,0.,1.)))
                self.assertIsNotNone(supervisor.retired_reason)
                self.assertEqual(supervisor.exchange(packet(151), deadline_s=monotonic()+1.).status, 'no_decision')

    def test_no_response_or_partial_response_past_budget_are_both_expired(self):
        for mode in ('late','partial'):
            with self.subTest(mode=mode), FrameSupervisor(worker_args(mode)) as supervisor:
                started = monotonic()
                response = supervisor.exchange(packet(), deadline_s=started+.18)
                self.assertLess(monotonic()-started, .6)  # Worker stalls 0.8 s; OS scheduling has no hard RT guarantee.
                self.assertEqual((response.status, response.control), ('deadline_expired', (0.,0.,1.)))
                self.assertEqual(supervisor.retired_reason, 'reply_deadline')
                self.assertEqual(supervisor.exchange(packet(151), deadline_s=monotonic()+1.).status, 'no_decision')

    def test_steering_requires_an_explicit_policy(self):
        with FrameSupervisor(worker_args('steer')) as longitudinal:
            reply = longitudinal.exchange(packet(), deadline_s=monotonic()+1.)
            self.assertEqual((reply.status, reply.control), ('no_decision',(0.,0.,1.)))
        with FrameSupervisor(worker_args('steer'),allow_steering=True) as curved:
            reply = curved.exchange(packet(), deadline_s=monotonic()+1.)
            self.assertEqual((reply.status, reply.control), ('candidate',(-.2,.4,0.)))

    def test_second_caller_and_cleanup_cannot_touch_in_flight_pipes(self):
        with TemporaryDirectory(prefix='call-ready-',dir=HERE) as directory:
            marker = Path(directory)/'ready'
            with FrameSupervisor(worker_args('late','tiny',str(marker))) as supervisor, ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(supervisor.exchange, packet(), deadline_s=monotonic()+.45)
                limit = monotonic()+.35
                while not marker.is_file() and monotonic()<limit:
                    sleep(.005)
                self.assertTrue(marker.is_file())
                second = packet(151)
                stop = supervisor.exchange(second, deadline_s=monotonic()+.5)
                self.assertEqual((stop.status,stop.stamp),('no_decision',second.stamp))
                with self.assertRaisesRegex(RuntimeError,'owns the pipes'):
                    supervisor.close()
                self.assertEqual(pending.result(timeout=1.).status,'deadline_expired')


class FullWireTest(unittest.TestCase):
    def test_full_request_with_stalled_reader_is_bounded_and_only_owned_child_is_reaped(self):
        unrelated = subprocess.Popen([sys.executable,'-B','-c','import time; time.sleep(4)'])
        self.addCleanup(lambda: unrelated.wait(timeout=2.))
        self.addCleanup(unrelated.terminate)
        with TemporaryDirectory(prefix='worker-ready-',dir=HERE) as directory:
            marker = Path(directory)/'ready'
            with FrameSupervisor(worker_args('blocked_stdin','full',str(marker))) as supervisor:
                probe_end = monotonic()+1.5
                while not marker.is_file() and monotonic()<probe_end:
                    sleep(.005)
                self.assertTrue(marker.is_file())  # Child ignores SIGTERM, and does not read a single byte.
                request = packet()
                self.assertEqual(sum(len(buf) for buf in request.bgra), 34_560_000)
                started = monotonic()
                reply = supervisor.exchange(request,deadline_s=started+.12)
                self.assertLess(monotonic()-started,.5)
                self.assertEqual((reply.status,reply.control),('deadline_expired',(0.,0.,1.)))
                self.assertEqual(supervisor.retired_reason,'request_deadline')
                self.assertIsNone(supervisor.returncode)  # No waiting/escalation inside the frame call.
                self.assertEqual(supervisor.close(terminate_grace_s=.01,reap_timeout_s=.5),-signal.SIGKILL)
                self.assertIsNone(unrelated.poll())

    def test_early_stdout_during_large_request_is_not_a_valid_reply(self):
        for mode in ('early_stdout','premature_valid'):
            with self.subTest(mode=mode), FrameSupervisor(worker_args(mode,'full')) as supervisor:
                reply = supervisor.exchange(packet(),deadline_s=monotonic()+1.)
                self.assertEqual((reply.status,reply.control),('no_decision',(0.,0.,1.)))
                self.assertEqual(supervisor.retired_reason,'early_stdout')

    def test_exact_published_packet_succeeds_without_thumbnail_mock(self):
        request = packet()
        self.assertEqual(sum(len(buf) for buf in request.bgra),wire.BODY_BYTES)
        with FrameSupervisor(worker_args('ok','full')) as supervisor:
            reply = supervisor.exchange(request,deadline_s=monotonic()+2.)
            self.assertEqual((reply.status,reply.source_sha256),('candidate',request.sha256))

    def test_upstream_module_accepts_python37_grammar(self):
        ast.parse((HERE/'carla_frame_supervisor.py').read_text(encoding='utf-8'),feature_version=(3,7))


if __name__ == '__main__':
    unittest.main()
