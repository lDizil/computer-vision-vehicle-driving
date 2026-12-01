from io import BytesIO
from math import nan
from pathlib import Path
import sys
from time import monotonic
import unittest

from carla_frame_supervisor import FrameSupervisor
from carla_live_worker import BenchFrameWorker, load_object_time, serve
from carla_wire import FrameStamp, HEIGHT, NavFix, RawObservation, WIDTH, read_reply, write_observation
from carla_worker_fixture import ScriptedHybrid
from hybrid_drive.safety.kinematics import KinematicLimits


SESSION = 'stdio.fixture'
AXLE = (-1.35,0.,-.2)
# A textured synthetic raster is only used to exercise the typed physical
# match in the all-blocked test; no image inference runs in this double.
PIXELS = ((bytes([10,22,44,255])*(WIDTH//2) + bytes([160,182,234,255])*(WIDTH//2))*HEIGHT,)*6


def packet(index=1, session=SESSION, delta_us=0):
    stamp = FrameStamp(session,1000+index,50_000*index+delta_us)
    pose = ((index-1)*.3,0.,0.,0.,0.,0.)
    return RawObservation(NavFix(stamp,pose,(6.,0.,0.,0.)),PIXELS)


def open_worker(backend, **overrides):
    defaults = dict(session=SESSION,rear_axle_in_actor_ue_m=AXLE,pinhole_verified=True,limits=KinematicLimits(.5,20.,8.,20.),
                    reply_budget_s=1.,slow_budget_s=.5)
    defaults.update(overrides)
    return BenchFrameWorker(backend,**defaults)


class WorkerTest(unittest.TestCase):
    def test_strict_factory_and_explicit_valid_timing_configuration(self):
        with self.assertRaisesRegex(TypeError, 'ObjectTimeHybrid'):
            load_object_time('carla_worker_fixture:wrong_factory')
        with self.assertRaisesRegex(ValueError, 'module:factory'):
            load_object_time('a:b:c')
        for options in (dict(same_frame_wait_s=.2),dict(same_frame_wait_s=nan,paused_simulator=True),
                        dict(slow_budget_s=.1,same_frame_wait_s=.2,paused_simulator=True),
                        dict(reply_budget_s=0.),dict(pinhole_verified=False)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                open_worker(ScriptedHybrid(),**options)

    def test_warmup_and_default_fast_do_not_wait_for_slow(self):
        model = ScriptedHybrid(wait_event=True)
        with open_worker(model) as worker:
            try:
                warmup = worker.handle(packet())
                self.assertEqual((warmup.status,warmup.control),('no_decision',(0.,0.,1.)))
                self.assertEqual(model.fast_calls,[])
                current = packet(11)
                answer = worker.handle(current)
                self.assertTrue(model.slow_started.wait(1.))
                self.assertFalse(model.slow_done.is_set())
                self.assertEqual((answer.stamp,answer.source_sha256),(current.stamp,current.sha256))
                self.assertEqual((answer.status,answer.control),('candidate',(0.,0.,0.)))
                self.assertEqual(model.captures,[('carla.stdio.fixture.1001','carla.stdio.fixture.1011')])
            finally:
                model.allowed.set()

    def test_paused_current_veto_unknown_and_confirmed_no_path_have_distinct_effects(self):
        for mode, status, command in (('veto','candidate',(0.,0.,.25)),('unknown','candidate',(0.,0.,0.)),
                                      ('blocked','inadmissible',(0.,0.,1.)),('fail','candidate',(0.,0.,0.))):
            with self.subTest(mode=mode), open_worker(ScriptedHybrid(mode),same_frame_wait_s=.3,
                                                       paused_simulator=True) as worker:
                worker.handle(packet())
                reply = worker.handle(packet(11))
                self.assertEqual(reply.status,status)
                self.assertTupleEqual(reply.control,command)

    def test_no_late_old_veto_even_when_the_next_frame_can_be_prepared(self):
        model = ScriptedHybrid('old_only',wait_event=True)
        with open_worker(model,same_frame_wait_s=.025,paused_simulator=True) as worker:
            try:
                worker.handle(packet())
                worker.handle(packet(2))
                first = worker.handle(packet(11))
                self.assertEqual(first.control,(0.,0.,0.))
                self.assertTrue(model.slow_started.wait(1.))
                self.assertFalse(model.slow_done.is_set())
                model.allowed.set()
                self.assertTrue(model.slow_done.wait(1.))
                next_packet = packet(12)
                following = worker.handle(next_packet)
                self.assertEqual((following.status,following.control),('candidate',(0.,0.,0.)))
                self.assertEqual((following.stamp,following.source_sha256),(next_packet.stamp,next_packet.sha256))
            finally:
                model.allowed.set()

    def test_invalid_packet_cannot_be_substituted_and_missing_history_does_not_reuse_fast(self):
        with open_worker(ScriptedHybrid()) as worker:
            worker.handle(packet())
            self.assertEqual(worker.handle(packet(11)).status,'candidate')
            for invalid in (packet(11),packet(12,'foreign'),packet(12,delta_us=50)):
                reply = worker.handle(invalid)
                self.assertEqual((reply.status,reply.control),('stale_frame',(0.,0.,1.)))
                self.assertEqual(reply.stamp,invalid.stamp)
            # At 1016 the required frame 1006 is absent. Never output the 1011 control.
            missing = packet(16)
            reply = worker.handle(missing)
            self.assertEqual((reply.status,reply.control),('no_decision',(0.,0.,1.)))
            self.assertEqual(reply.stamp,missing.stamp)
            self.assertEqual(worker.handle(packet(26)).status,'candidate')

    def test_local_fast_budget_expiry_refuses_current_result(self):
        with open_worker(ScriptedHybrid(fast_delay=.35),reply_budget_s=.2) as worker:
            worker.handle(packet())
            answer = worker.handle(packet(11))
            self.assertEqual((answer.status,answer.control),('deadline_expired',(0.,0.,1.)))

    def test_process_worker_keeps_native_stdout_out_of_the_camera_wire(self):
        script = Path(__file__).with_name('carla_live_worker.py')
        argv = [sys.executable,'-B','-u',str(script),'--factory','carla_worker_fixture:visible_veto_fixture',
                '--session',SESSION,'--rear-axle-in-actor-ue-m',*map(str,AXLE),'--pinhole-verified',
                '--reply-budget-s','1.5','--slow-budget-s','1','--same-frame-wait-s','.3','--paused-simulator']
        with FrameSupervisor(argv) as supervisor:
            before, current = packet(), packet(11)
            # Startup is included only in the warm-up exchange, not in the
            # second frame's budget. No model weights are used by this test.
            first = supervisor.exchange(before,deadline_s=monotonic()+6.)
            second = supervisor.exchange(current,deadline_s=monotonic()+1.5)
            self.assertEqual((first.stamp,first.source_sha256,first.status),
                             (before.stamp,before.sha256,'no_decision'))
            self.assertEqual((second.stamp,second.source_sha256,second.status),
                             (current.stamp,current.sha256,'candidate'))
            self.assertTupleEqual(second.control,(0.,0.,.25))
            self.assertIsNone(supervisor.retired_reason)

    def test_malformed_stream_cannot_yield_an_attributed_reply(self):
        with open_worker(ScriptedHybrid()) as worker:
            sink = BytesIO()
            with self.assertRaises(ValueError):
                serve(BytesIO(b'MVF1\x00\x00'),sink,worker)
            self.assertIsNone(read_reply(sink))


if __name__=='__main__':
    unittest.main()
