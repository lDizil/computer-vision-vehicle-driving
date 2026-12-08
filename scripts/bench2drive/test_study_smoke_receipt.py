import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from study.smoke_receipt import SENSORS, inspect


class SmokeReceiptTest(unittest.TestCase):
    def test_callback_and_model_hashes_do_not_attest_physical_execution(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            cb, model = [], []
            for i in range(13):
                cb.append(dict(frame_id=20+i,sensor_count=9,wire_sha256='a'*64,
                               camera_sha256={k:str(i) for k in SENSORS},
                               pose_xyz_rpy_ue=[i,0,0,0,0,0],motion_ue=[1,0,0,0],command={'kind':'new_plan'}))
                model.append('MV_FRAME_TRACE '+json.dumps({'frame':20+i,'source_sha256':'a'*64}))
            (root/'trace.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in cb))
            (root/'worker.log').write_text('\n'.join([*model,'MV_LOADED_MODEL '+json.dumps({'status':'worker_factory_loaded'})]))
            result = inspect(root)
            self.assertEqual(result['consecutive_full_sensor_packets'], 13)
            self.assertEqual(result['bound_worker_receipts'], 13)
            self.assertEqual(result['bound_plans_with_pose_and_pixel_change_next_callback'], 12)
            self.assertFalse(result['vehicle_state_feedback_verified'])
            self.assertFalse(result['calibration_verified'])

    def test_linux_model_receipt_must_match_exact_active_weight_hashes(self):
        from study.matrix import _verify_model_load

        a, b = 'a'*64, 'b'*64
        load = {'status':'worker_factory_loaded','runtime':{'system':'Linux'},'launch_manifest_sha256':b,
                'verified_model_assets':{'cache/fast-metric-stage2-v1/trial/heads/fit/vision.safetensors':a,
                    'cache/fast-ground-road-v1/trial/fit/fits/ground_history.safetensors':a,
                    'cache/paired-slow-v1/fit/results/bridge-projector.safetensors':a},
                'verified_alignment_backbones':{k:{'files':{'model.safetensors':{'sha256':a}}} for k in ('vision','language')},
                'verified_sparse4d':{'checkpoint_sha256':a}}
        weights = {k:{'sha256':a} for k in ('fast_head','road_head','fast_backbone','slow_model','bridge','independent_detector')}
        _verify_model_load(load,weights,b)
        for bad in ({k:v for k,v in weights.items() if k != 'road_head'},
                    {**weights,'slow_model':{'sha256':b}}):
            with self.assertRaisesRegex(ValueError,'six component weights'):
                _verify_model_load(load,bad,b)
        with self.assertRaisesRegex(ValueError,'pinned launch profile'):
            _verify_model_load(load,weights,a)
