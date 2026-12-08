from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pace_test as pace
from carla_wire import ControlReply


PIXELS = b'\x11\x55\x77\xff'*(pace.CAMERA_BYTES//4)
SAMPLE = pace.Sample({'source_frame_id':31,'source_sim_time_s':1.55,'source_observation_sha256':'5'*64},
                     (0.,0.,.36,0.,0.,0.),(1.,0.,0.,0.),None,(PIXELS,)*6)


class FakeClock:
    def __init__(self):
        self.ns = 1_000_000_000

    def __call__(self):
        return self.ns

    def sleep(self, duration):
        self.ns += round(duration*1e9)


class ScheduledLane:
    def __init__(self, clock, service_ns):
        self.clock,self.service = clock,service_ns

    def __enter__(self):
        return self

    def __exit__(self,*_):
        pass

    def submit(self,_,supervisor,frame,sample,clock,budget):
        opened=clock()
        arrived=opened+self.service.get(frame,10_000_000)
        packet=pace._packet(frame,sample)
        reply=ControlReply(packet.stamp,packet.sha256,'candidate',(0.,.3,0.))

        def result():
            self.clock.ns=max(self.clock.ns,arrived)
            return packet.sha256,opened,arrived,reply

        return SimpleNamespace(done=lambda:clock()>=arrived, result=result)


class PaceScheduleTest(unittest.TestCase):
    def test_slow_pipe_drops_busy_ticks_without_running_the_clock_late(self):
        clock=FakeClock()
        lane=ScheduledLane(clock,{pace.FIRST_FRAME:95_000_000})
        rows,origin,_=pace.schedule(SimpleNamespace(retired_reason=None),[SAMPLE,SAMPLE],5,1,1,'A',
                                    clock=clock,sleeper=clock.sleep,lane_factory=lambda **_:lane)
        self.assertEqual(len(rows),5)
        self.assertEqual([r['capture_ns'] for r in rows],[origin+i*pace.PERIOD_NS for i in range(5)])
        self.assertEqual([r['dispatch'] for r in rows],['submitted','host_transport_busy','submitted','submitted','submitted'])
        self.assertEqual(rows[0]['wire_status'],'candidate')
        self.assertEqual(rows[0]['command']['kind'],'protective')  # Late reply never rewrites an earlier tick.
        self.assertEqual(rows[2]['command']['source_frame_id'],pace.FIRST_FRAME+2)
        self.assertEqual(rows[0]['source_label']['source_frame_id'],31)
        self.assertEqual(rows[0]['sim_time_s'],1.)  # Timing label is the new replay grid.

    def test_stride_retains_all_nominal_input_rows(self):
        clock=FakeClock()
        lane=ScheduledLane(clock,{})
        rows,_,_=pace.schedule(SimpleNamespace(retired_reason=None),[SAMPLE,SAMPLE],11,0,10,'D',
                               clock=clock,sleeper=clock.sleep,lane_factory=lambda **_:lane)
        self.assertEqual(sum(r['dispatch']=='submitted' for r in rows),2)
        self.assertEqual(sum(r['dispatch']=='not_sampled_by_profile' for r in rows),9)
        self.assertEqual([r['frame_id'] for r in rows],list(range(20,31)))
        self.assertEqual(rows[-1]['source_sample_index'],1)


def bound_fixture(mode='D'):
    clock=FakeClock()
    lane=ScheduledLane(clock,{})
    raw,origin,_=pace.schedule(SimpleNamespace(retired_reason=None),[SAMPLE,SAMPLE],5,1,1,mode,
                               clock=clock,sleeper=clock.sleep,lane_factory=lambda **_:lane)
    worker={}
    for i,r in enumerate(raw):
        start=r['capture_ns']+10_000_000
        record={'source_sha256':r['wire_sha256'],'session':pace.SESSION,'study_mode':mode,
                'sim_us':r['frame_id']*pace.FRAME_PERIOD_US,'worker_received_s':(r['capture_ns']+1_000_000)/1e9,
                'fast_ready_s':(start-1_000_000)/1e9,'trigger':'disabled' if mode=='A' else 'not_triggered'}
        if mode=='D' and i in (0,1,3):
            record.update(trigger='launched',slow_request_id=f'r{i}',slow_submitted_s=start/1e9,
                          slow_deadline_s=(start+300_000_000)/1e9)
        worker[r['frame_id']]=record
    finished_ns=raw[1]['capture_ns']+65_000_000
    completions={'r0':{'status':'returned','start_s':raw[0]['capture_ns']/1e9+.01,'end_s':raw[0]['capture_ns']/1e9+.02},
                 'r1':{'status':'returned','start_s':raw[1]['capture_ns']/1e9+.01,'end_s':finished_ns/1e9}}
    meta = {'schema_version':1,'scope':pace.SCOPE,'evidence':'diagnostic','mode':mode,'clock':'monotonic_ns',
            'independent_tick':True,'wait_for_slow':False,'first_frame_id':20,'input_hz':20.,'input_frames':5,
            'warmup_frames':1,'max_capture_jitter_ms':12.,'main_start_ns':origin+pace.PERIOD_NS,
            'main_end_ns':origin+5*pace.PERIOD_NS,'profile_id':'test','workload_sha256':'1'*64,
            'real_models_verified':True,'equipment':None}
    return raw,worker,completions,meta


class PaceJoinTest(unittest.TestCase):
    def test_censored_requests_and_busy_capture_remain_in_denominator(self):
        rows,worker,completions,meta=bound_fixture()
        pace.bind(rows,worker,completions,'D')
        report=pace._arm(meta,rows)
        self.assertEqual(report['metrics']['slow_launched_per_input']['denominator'],4)
        self.assertEqual(report['metrics']['slow_launched_per_input']['numerator'],2)
        self.assertEqual(report['counts']['slow_status']['stale'],1)
        self.assertEqual(report['counts']['slow_status']['unfinished'],1)
        self.assertEqual(report['proxy_only']['worker_completed_within_300ms_per_launch']['fraction'],.5)
        self.assertEqual(report['metrics']['slow_usable_within_300ms_per_launch']['denominator'],2)
        self.assertEqual(report['metrics']['slow_applied_per_launch']['fraction'],0.)
        self.assertIn('not_target_carla_sensor_load',report['qualification_blockers'])

    def test_corrupt_worker_hash_never_authorizes_a_command(self):
        rows,worker,completions,_=bound_fixture('A')
        worker[20]['source_sha256']='f'*64
        with self.assertRaisesRegex(ValueError,'not bound'):
            pace.bind(rows,worker,completions,'A')

    def test_completing_at_300_ms_boundary_is_timeout_not_usable(self):
        rows,worker,completions,meta=bound_fixture()
        request = worker[21]
        completions['r1']['end_s']=request['slow_deadline_s']
        # A later request would overlap: remove it for this focused single-flight fixture.
        worker[23]['trigger']='not_triggered'
        pace.bind(rows,worker,completions,'D')
        report=pace._arm(meta,rows)
        self.assertEqual(report['counts']['slow_status']['timeout'],1)
        self.assertEqual(report['metrics']['slow_usable_within_300ms_per_launch']['fraction'],0.)

    def test_missing_receipt_discards_unverified_publication(self):
        rows,worker,completions,meta=bound_fixture('A')
        del worker[22]
        pace.bind(rows,worker,completions,'A')
        report=pace._arm(meta,rows)
        self.assertEqual(rows[2]['command']['kind'],'none')
        self.assertEqual(report['proxy_only']['unverified_proxy_publication_count'],1)

    def test_pair_requires_same_presealed_workload_and_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            paths={}
            for mode in ('A','D'):
                path=root/mode
                path.mkdir()
                paths[mode]=path
                rows,worker,completions,meta=bound_fixture(mode)
                pace.bind(rows,worker,completions,mode)
                pace._rows_file(path/'frames.jsonl',rows)
                log=path/'worker.log'
                log.write_text(f'{mode} fixture evidence\n',encoding='utf-8')
                meta.update(trace_sha256=pace.file_sha256(path/'frames.jsonl'),worker_log_sha256=pace.file_sha256(log),
                            execution_environment={'execution_sha256':'5'*64})
                pace.write_json(path/'meta.json',meta)
            result=pace.compare(paths['A'],paths['D'],root/'summary.json')
            self.assertTrue(result['attested_execution_match'])
            self.assertFalse(result['qualifying_comparison'])
            self.assertFalse(result['physical_actuator_evidence'])
            (paths['D']/'worker.log').write_text('tampered',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'differ from the sealed'):
                pace.compare(paths['A'],paths['D'],root/'bad.json')


class PreservedWorkloadTest(unittest.TestCase):
    def test_lossless_pack_reloads_bound_cameras_then_rejects_drift(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'input'
            second=replace(SAMPLE,label={**SAMPLE.label,'source_frame_id':42})
            with patch.object(pace,'_synthetic_samples',return_value=iter((SAMPLE,second))):
                prepared=pace.prepare(root)
            meta,checksum,samples=pace.load_workload(root)
            self.assertEqual(checksum,prepared['workload_sha256'])
            self.assertEqual(meta['source_type'],'synthetic_metric_raster_bgra')
            self.assertEqual(samples[1].cameras,SAMPLE.cameras)
            filename=root/'sample-0-CAM_F0.bgra.deflate'
            filename.write_bytes(filename.read_bytes()+b'x')
            with self.assertRaisesRegex(ValueError,'differ from the frozen source excerpt'):
                pace.load_workload(root)


if __name__ == '__main__':
    unittest.main()
