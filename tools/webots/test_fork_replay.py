from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import fork_replay as fork


class ReplayTest(unittest.TestCase):
    def setUp(self):
        root=tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root=Path(root.name)
        self.source,self.replay=(self.root/name for name in ('original','branch'))
        for path in (self.source,self.replay):
            world=path/'project/worlds/episode.wbt'
            world.parent.mkdir(parents=True)
            world.write_text('fixture not a real world\n')
        self.w=fork._digest(self.source/'project/worlds/episode.wbt')
        self.eval_start=11
        self.fixed={'candidate_id':'hold','interval_s':.5,'ego_poses':[[0.,0.,0.] for _ in range(5)]}
        self.alt={'candidate_id':'roll','interval_s':.5,'ego_poses':[[i*.2,0.,0.] for i in range(1,6)]}
        worker={'frame':self.eval_start,'source_sha256':'5'*64,'fast_choice_id':'hold','selected_id':'hold',
                'candidate_poses':[self.fixed,self.alt],'fast_eligible_ids':['hold','roll']}
        geometry=[[v['candidate_id'],v['interval_s'],v['ego_poses']] for v in worker['candidate_poses']]
        worker['fast_candidates_sha256']=fork.sha256(fork.json.dumps(geometry,separators=(',',':')).encode()).hexdigest()
        load={k:'fixture' for k in ('launch_manifest_sha256','status','repository_sources_sha256','verified_model_assets','verified_sparse4d')}
        for path in (self.source,self.replay):
            (path/'worker.log').write_bytes(b'MV_LOADED_MODEL '+fork._encoded(load)+b'\nMV_FRAME_TRACE '+fork._encoded(worker)+b'\n')
        self.rows=[]
        self.references=[]
        for i in range(1,62):
            control=fork._control(self.fixed['ego_poses'],max(0,min(i-self.eval_start,49)),0.,0.)
            row={'frame_id':i,'sim_time_s':i*.05,'camera_sha256':{'fixture':str(i)},'observation_sha256':fork._hash(i),
                 'wire_sha256':'5'*64 if i==self.eval_start else None,'pose_xyz_enu':[0.,0.,.36],
                 'pose_xyz_rpy_ue':[0.,0.,.36,0.,0.,0.],'motion_ue':[0.,0.,0.,0.], 'actuator':control,
                 'command_applied':i<61,'actuator_readback':dict(control),
                 'next_sensor':{'frame_id':i+1,'camera_sha256':{'fixture':str(i+1)}}}
            if self.eval_start<=i<61:
                row['fork_target']={'candidate_id':'hold','source_frame_id':self.eval_start,'control_override':True}
            self.rows.append(row)
            state={'position_enu_m':[0.,0.,.36],'velocity_enu':[0.]*6,'rotation_enu':[1,0,0,0,1,0,0,0,1],'yaw_rad':0.}
            actor={**state,'actor_id':'pedestrian','type':'pedestrian','clearance_m':2.}
            self.references.append({'frame_id':i,'sim_time_s':i*.05,'scenario':'fixture','seed':5,'ego':state,
                                    'actors':[actor],'contacts':[], 'scenario_state':{'world_sha256':self.w,'script_phase_frame':i}})
        self.plan={'scope':fork._SCOPE,'frame_id':11,'window_id':'test/seed5/f11','scenario':'fixture','seed':5,
                   'world_sha256':self.w,'wire_sha256':'5'*64,'fast_candidates_sha256':worker['fast_candidates_sha256'],
                   'fast_choice_id':'hold','nomination':{'id':'roll','kind':'declared_bank_member'},
                   'arms':{'fast':self.fixed,'alternative':self.alt},
                   'decision_state_sha256':fork._state(self.references[self.eval_start-1],self.w)}
        for path in (self.source,self.replay):
            self._saved(path,self.rows,self.references)

    def _saved(self,path,records,refs):
        (path/'trace.jsonl').write_bytes(b''.join(fork._encoded(row)+b'\n' for row in records))
        (path/'referee.jsonl').write_bytes(b''.join(fork._encoded(row)+b'\n' for row in refs))

    def test_verifies_full_fifty_applied_steps_and_51st_state(self):
        result=fork._check(self.plan,self.source,self.replay,'fast')
        self.assertTrue(result['prefix_verified'])
        self.assertTrue(result['tracking_verified'])
        self.assertEqual(len(result['fork_execution']),50)
        self.assertEqual(result['covered_s'],2.5)
        self.assertIs(result['contact'],False)
        self.assertEqual(result['min_clearance_m'],2.)
        self._saved(self.replay,self.rows[:-1],self.references[:-1])
        partial=fork._check(self.plan,self.source,self.replay,'fast')
        self.assertEqual(partial['status'],'horizon_incomplete')
        self.assertIsNone(partial['contact'])

    def test_prefix_rejects_pose_or_camera_change_and_does_not_infer_contact(self):
        stale=deepcopy(self.rows)
        stale[7]['camera_sha256']={'fixture':'other'}
        self._saved(self.replay,stale,self.references)
        status=fork._check(self.plan,self.source,self.replay,'fast')
        self.assertEqual(status['status'],'prefix_mismatch')
        self.assertIsNone(status['contact'])
        self.assertLessEqual(status['first_unmatched_frame'],8)

    def test_actor_schedule_change_is_not_scored(self):
        refs=deepcopy(self.references)
        refs[25]['actors'][0]['position_enu_m']=[4,5,6]
        self._saved(self.replay,self.rows,refs)
        result=fork._check(self.plan,self.source,self.replay,'fast')
        self.assertEqual(result['status'],'scripted_actor_state_mismatch')
        self.assertEqual(result['first_unmatched_actor_frame'],26)
        self.assertIsNone(result['contact'])

    def test_tracking_miss_preserves_positive_contacts_but_never_no_contact(self):
        refs=deepcopy(self.references)
        refs[21]['ego']['position_enu_m']=[.26,0.,.36]
        refs[22]['contacts']=[{'type':'pedestrian','actor_id':'pedestrian','points_enu_m':[[.5,.4,.7]]}]
        self._saved(self.replay,self.rows,refs)
        result=fork._check(self.plan,self.source,self.replay,'fast')
        self.assertFalse(result['tracking_verified'])
        self.assertEqual(result['status'],'tracking_outside_envelope')
        self.assertIs(result['contact'],True)
        self.assertEqual(result['first_contact_frame'],23)
        self.assertEqual(result['covered_s'],2.5)

    def test_pair_respects_missing_and_checksum(self):
        p=self.root/'fork-plan.json'
        fork._write(p,self.plan)
        fork._write(self.root/'fork-plan-integrity.json',{'fork_plan_sha256':fork._digest(p)})
        result=fork.pair(self.root)
        self.assertFalse(result['eligible_for_requested_window_label'])
        self.assertEqual(result['arms']['fast']['status'],'missing')
        p.write_bytes(p.read_bytes()+b'\n')
        with self.assertRaisesRegex(ValueError,'plan changed'):
            fork.pair(self.root)

    def test_controller_scope_refuses_curved_or_unknown_candidate(self):
        turn=deepcopy(self.alt)
        turn['ego_poses'][2][1]=.1
        bank={'fast_eligible_ids':['hold','roll'],'candidate_poses':[self.fixed,turn]}
        with self.assertRaisesRegex(ValueError,'straight'):
            fork._candidate(bank,'roll')
        with self.assertRaisesRegex(ValueError,'kinematically eligible'):
            fork._candidate(bank,'unknown')
        self.assertEqual(fork._interpolate(self.alt['ego_poses'],50)[0],1.)
        ahead=fork._control(self.alt['ego_poses'],0,0.,0.)
        self.assertGreater(ahead['throttle'],0.)
        self.assertEqual(ahead['brake'],0.)
        overspeed=fork._control(self.alt['ego_poses'],0,0.,3.)
        self.assertGreater(overspeed['brake'],0.)
        self.assertEqual(overspeed['throttle'],0.)


if __name__=='__main__':
    unittest.main()
