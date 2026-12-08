"""Purely local fixture tests; no VM, downloads or native model invocation."""

from io import BytesIO
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tools.webots.headless import raw_audit as audit
from carla_wire import CAMERA_BYTES, ControlReply, FrameStamp, NavFix, RawObservation, RouteIntent, write_observation


_A,_B,_C = ('a'*64,'b'*64,'c'*64)
_TEST_PIXELS = tuple(bytes([6*i])*CAMERA_BYTES for i in range(6))


def _packet(frame, *, shift_us=0, session='raw.fixture', route=True):
    stamp=FrameStamp(session,frame,frame*50_000+20_000+shift_us)
    return RawObservation(NavFix(stamp,(3.+frame,2.,5.,0.,0.,7.),(8.,-.1,2.,0.)),_TEST_PIXELS,
                          RouteIntent(4.,.1,10.,3.) if route else None)


def _staged(folder,targets=(21,)):
    writer=audit.RawAuditWriter(folder,targets,_A,73)
    for frame in sorted(writer.frames):
        writer.record(_packet(frame))
    writer.seal()
    return writer,audit.open_bundle(folder)


def _worker_model(digest=_A):
    return {'launch_manifest_sha256':digest,'status':'worker_factory_loaded','inference_run':False,
            'schema':'mv-native-object-time-preflight-v1','verified_model_assets':{f'weights{i}':_B for i in range(7)},
            'verified_alignment_backbones':{'language':{'files':{'lang':_B}},'vision':{'files':{'vision':_B}}},
            'verified_sparse4d':{'checkpoint_sha256':_C}, 'repository_sources_sha256': {
                'scripts/bench2drive/carla_live_worker.py':_B,'scripts/bench2drive/native_worker_factory.py':_C},
            'source_sha256':dict.fromkeys(('metric_observer','metric_preprocessing','native_cycle','trace_runtime'),_B),
            'factory':'fixture','backend':'fixture','timed_model_version':'test','composition':{'fast':'fixture'},
            'runtime':{'model_device':'cpu','system':'Linux','machine':'x86_64','model_devices':dict.fromkeys(('bridge','dino','geometry_boxes',
                         'geometry_road','independent_detector','pythia'),'cpu')},
            'models':{'fixture':'not a real inference'},'active_box_profile':'pinned-original','reuse_adjacent_features':True,
            'fast_pace_target_mps':5.,'mac_fast_component_mps':False}


def _worker_frame(frame,ablation=False):
    packet=_packet(frame)
    signal={'frame':frame,'source_sha256':packet.sha256,'session':packet.stamp.session,
            'sim_us':packet.stamp.sim_us,'study_mode':'A','worker_status':'missing_history','status':'no_decision'}
    if frame==21:
        ids=['maintain','brake']
        geom=[('maintain',.5,[[1.,0.,0.],[2.,0.,0.]]),('brake',.5,[[0.,0.,0.],[0.,0.,0.]])]
        digest=sha256(json.dumps(geom,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        signal.update(fast_candidates_sha256=digest,fast_choice_id='maintain',fast_eligible_ids=ids,trigger='disabled',
                      selected_id='maintain',
                      worker_status='fast_only',status='candidate',
                      candidate_poses=[{'candidate_id':k,'interval_s':dt,'ego_poses':p} for k,dt,p in geom])
        if ablation:
            signal['input_ablation']={k:{'order':ids,'selected_id':'maintain','shared_margins':{'maintain':0.,'brake':1.},
                                      'independent_margins':None,
                                      'independent_status':'independent_ablation' if k=='no_independent' else 'no_pair_evidence'}
                   for k in ('full','no_direct_side_rgb','no_fast_boxes','no_independent')}
    return signal


def _write_log(path, model, records, *, seed=73):
    rows=[f'MV_STUDY_SEED {seed}',f'MV_LOADED_MODEL {json.dumps(model)}',*(f'MV_FRAME_TRACE {json.dumps(x)}' for x in records)]
    path.write_text('\n'.join(rows)+'\n')


class RawAuditTest(TestCase):
    def test_lossless_packet_bytes_and_exact_original_identity(self):
        with TemporaryDirectory() as work:
            path=Path(work)/'pair'
            _writer,reader=_staged(path)
            before,now=reader.pair(21)
            self.assertEqual((before.stamp,now.stamp),(_packet(11).stamp,_packet(21).stamp))
            self.assertEqual(now.navigation,_packet(21).navigation)
            self.assertEqual(now.route_intent,_packet(21).route_intent)
            self.assertEqual(now.bgra,_TEST_PIXELS)
            self.assertEqual(now.sha256,_packet(21).sha256)
            wire=BytesIO(); write_observation(wire,_packet(21))
            self.assertEqual(sha256(wire.getbuffer()).hexdigest(), sha256((path/'frame-0000000000000021.mvf').read_bytes()).hexdigest())
            self.assertEqual(reader.targets,(21,))
            self.assertEqual(reader.seed,73)

    def test_out_of_grid_missing_reuse_and_bound(self):
        with TemporaryDirectory() as work:
            p=Path(work)/'pair'
            for frames in ((21,31,41,51),(21,21),(9,),(21,11)):
                with self.assertRaises(ValueError):
                    audit.RawAuditWriter(p,frames,_A,73)
                self.assertFalse(p.exists())
            a=audit.RawAuditWriter(p,[21,31,41],_A,73)
            self.assertEqual(a.frames,{11,21,31,41})
            self.assertFalse(a.finished)
            with self.assertRaisesRegex(ValueError,'preregistered'):
                a.record(_packet(25))
            a.record(_packet(11))
            for alien in (_packet(21,shift_us=1),_packet(21,session='other')):
                with self.assertRaisesRegex(ValueError,'exact Webots'):
                    a.record(alien)
            with self.assertRaisesRegex(ValueError,'missing'):
                a.seal()
            self.assertFalse((p/'capture.json').exists())
            self.assertEqual(sorted(x.suffix for x in p.iterdir()),['.mvf'])
            with self.assertRaises(FileExistsError):
                audit.RawAuditWriter(p,[21],_A,73)

    def test_atomic_no_replace_and_tamper_errors(self):
        with TemporaryDirectory() as work:
            p=Path(work)/'pair'
            broken=Path(work)/'unknown-pair'
            p.symlink_to(broken,target_is_directory=True)
            with self.assertRaises(FileExistsError):
                audit.RawAuditWriter(p,[21],_A,73)
            self.assertFalse(broken.exists())
            p.unlink()
            a=audit.RawAuditWriter(p,[21],_A,73)
            with patch.object(audit,'write_observation',side_effect=RuntimeError('mid-write')):
                with self.assertRaisesRegex(RuntimeError,'mid-write'):
                    a.record(_packet(11))
            self.assertEqual(list(p.iterdir()),[])
            a.record(_packet(11)); a.record(_packet(21)); self.assertTrue(a.finished); a.seal()
            with self.assertRaises(ValueError): a.seal()
            with self.assertRaises(ValueError): a.record(_packet(21))
            saved=p/'frame-0000000000000021.mvf'
            self.assertEqual(saved.stat().st_mode & 0o777,0o400)
            saved.chmod(0o600)
            with saved.open('r+b') as f:
                f.seek(-10,2); f.write(b' changed! ')
            with self.assertRaisesRegex(ValueError,'SHA-256|unmodified'):
                audit.open_bundle(p).frame(21)

    def test_index_rejects_serialized_growth_unknown_files_and_duplicate_keys(self):
        with TemporaryDirectory() as work:
            p=Path(work)/'pair'; _writer,bundle=_staged(p)
            new=p/'extra.mvf'; new.touch()
            with self.assertRaisesRegex(ValueError,'only its sealed receipt'):
                audit.open_bundle(p)
            new.unlink()
            fixed=p/'frame-0000000000000021.mvf'; fixed.chmod(0o600)
            with fixed.open('ab') as stream: stream.write(b'extra')
            with self.assertRaisesRegex(ValueError,'changed size'):
                bundle.frame(21)
            manifest=p/'capture.json'; manifest.chmod(0o600)
            manifest.write_bytes(manifest.read_bytes().replace(b'"seed": 73',b'"seed": 73, "seed": 73'))
            with self.assertRaisesRegex(ValueError,'Duplicate'):
                audit.open_bundle(p)

    def test_exact_native_receipts_or_refuse_overlay_changes(self):
        with TemporaryDirectory() as work:
            r=Path(work); _writer,bundle=_staged(r/'pair')
            source,audited=r/'source.log',r/'audited.log'
            _write_log(source,_worker_model(),[_worker_frame(11),_worker_frame(21)])
            _write_log(audited,_worker_model(_B),[_worker_frame(11),_worker_frame(21,True)])
            with self.assertRaisesRegex(ValueError,'launch manifest'):
                audit.attest_replay(bundle,21,source,audited)
            match=audit.attest_replay(bundle,21,source,audited,replay_manifest_sha256=_B)
            self.assertEqual(match['source_observation_sha256'],_packet(21).sha256)
            self.assertFalse(match['actuation_in_scope'])
            self.assertIsNone(match['arms']['no_independent']['independent_margins'])
            changed=_worker_model(_B); changed['runtime']['model_device']='gpu'
            _write_log(audited,changed,[_worker_frame(11),_worker_frame(21,True)])
            with self.assertRaisesRegex(ValueError,'frozen CPU'):
                audit.attest_replay(bundle,21,source,audited,replay_manifest_sha256=_B)
            _write_log(audited,_worker_model(),[_worker_frame(11),_worker_frame(21,True)],seed=74)
            with self.assertRaisesRegex(ValueError,'seed'):
                audit.attest_replay(bundle,21,source,audited)
            changed_choice=_worker_frame(21,True); changed_choice['fast_choice_id']='brake'
            _write_log(audited,_worker_model(),[_worker_frame(11),changed_choice])
            with self.assertRaisesRegex(ValueError,'original ordered Fast'):
                audit.attest_replay(bundle,21,source,audited)

    def test_late_ranking_cannot_be_attested_as_a_command(self):
        with TemporaryDirectory() as work:
            folder=Path(work)
            _,bundle=_staged(folder/'pair')
            source,audited=folder/'source.log',folder/'audited.log'
            warm,original=_worker_frame(11),_worker_frame(21)
            _write_log(source,_worker_model(),[warm,original])
            late=_worker_frame(21,True)
            late.update(status='deadline_expired',selected_id=None,worker_wall_s=32.,control=[0.,0.,1.])
            _write_log(audited,_worker_model(),[warm,late])
            with self.assertRaisesRegex(ValueError,'explicit late shadow'):
                audit.attest_replay(bundle,21,source,audited)
            proof=audit.attest_replay(bundle,21,source,audited,allow_late_shadow=True)
            self.assertEqual(proof['scope'],'webots_local_late_shadow_only')
            self.assertFalse(proof['actuation_in_scope'])
            self.assertEqual(proof['fast_choice_id'],original['fast_choice_id'])
            self.assertEqual(proof['worker_wall_s'],32.)
            for bad in ({'control':[0.,.5,0.]},{'selected_id':'maintain'},{'lease':{'control':[0.,0.,1.]}}):
                with self.subTest(bad=bad):
                    _write_log(audited,_worker_model(),[warm,dict(late,**bad)])
                    with self.assertRaisesRegex(ValueError,'control authority|protective stop'):
                        audit.attest_replay(bundle,21,source,audited,allow_late_shadow=True)
            _write_log(audited,_worker_model(),[warm,dict(late,input_ablation={})])
            with self.assertRaisesRegex(ValueError,'input-ablation'):
                audit.attest_replay(bundle,21,source,audited,allow_late_shadow=True)

    def test_replay_feeds_only_two_ordered_exact_packets_and_discards_controls(self):
        with TemporaryDirectory() as work:
            _writer,bundle=_staged(Path(work)/'pair')
            class Endpoint:
                retired_reason=None
                def __init__(self): self.frames=[]
                def exchange(self,packet,*,deadline_s):
                    self.frames.append((packet.stamp.frame,packet.sha256,deadline_s))
                    f=packet.stamp.frame
                    return ControlReply(packet.stamp,packet.sha256,'candidate' if f==21 else 'no_decision',
                                        (0.,.5,0.) if f==21 else (0.,0.,1.))
            endpoint=Endpoint()
            self.assertIsNone(audit.exchange_pair(bundle,21,endpoint))
            self.assertEqual([(n,d) for n,d,_ in endpoint.frames], [(f,_packet(f).sha256) for f in (11,21)])
