from dataclasses import asdict
from hashlib import sha256
import json
from math import degrees, hypot, pi
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from world import (
    ACCEL, CAR_CENTER_FROM_AXLE_M, CAR_SIZE_LWH_M, GPS, HEIGHT, IMU, LEGACY_SCENARIOS, LINUX_CONFLICTS,
    LINUX_CONTROLS, REAR_AXLE_IN_ACTOR_UE_M, SCENARIOS, STEP_MS, WIDTH, render_world, rig_cameras, scenario_spec,
)
from controllers.mv_referee.mv_referee import (
    _assert_actor_position, actor_position, common_contacts, footprint, footprint_clearance, run, stage_actor, terminal,
)


class WorldTest(unittest.TestCase):
    def test_stock_camera_geometry_and_isolated_ports(self):
        root = Path('/tmp/test-car-assets')
        with patch('world.verify_assets', return_value=root):
            world = render_world('pedestrian-clear', 73, root)
            repeat = render_world('pedestrian-clear', 73, root)
            other_seed = render_world('pedestrian-clear', 74, root)
        self.assertEqual(world,repeat)
        self.assertNotEqual(world,other_seed)
        self.assertIn(f'basicTimeStep {STEP_MS}',world)
        self.assertIn('coordinateSystem "ENU"',world)
        self.assertIn('controller "mv_referee"',world)
        self.assertNotIn('https://',world)
        self.assertNotIn('Recognition',world)
        self.assertEqual(world.count('Camera {'),6)
        for name,_,angle,fov in rig_cameras():
            self.assertIn(f'Camera {{ name "{name}"',world)
            self.assertIn(f'width {WIDTH} height {HEIGHT} fieldOfView {fov:.12g}',world)
        self.assertEqual([round(degrees(camera[2])) for camera in rig_cameras()],[0,55,-55,115,-115,-180])
        self.assertAlmostEqual(rig_cameras()[0][1][2],1.65 + REAR_AXLE_IN_ACTOR_UE_M[2])
        for name in (GPS,IMU,ACCEL):
            self.assertEqual(world.count(f'name "{name}"'),1)
        driver_segment = world.split('DEF MV_EGO Car {')[1].split('DEF MV_REFEREE')[0]
        self.assertNotIn('cross-person',driver_segment)
        self.assertIn('supervisor FALSE',driver_segment)

    def test_registration_is_bounded_and_distinguishes_development_geometries(self):
        self.assertEqual(set(SCENARIOS),set(LEGACY_SCENARIOS)|set(LINUX_CONFLICTS)|set(LINUX_CONTROLS))
        self.assertFalse(scenario_spec('open',0).actors)
        self.assertEqual(len(scenario_spec('calibration',0).landmarks),3)
        development, independent, mirror = (scenario_spec(name,0) for name in (
            'pedestrian-clear','pedestrian-occluded','pedestrian-occluded-mirror'))
        self.assertNotEqual(development.actors[0].start_enu_m,independent.actors[0].start_enu_m)
        self.assertNotEqual(independent.actors[0].start_enu_m,mirror.actors[0].start_enu_m)
        self.assertEqual(independent.actors[1].actor_id,'parked-van')
        self.assertGreater(independent.actors[0].start_enu_m[1],0)
        self.assertLess(mirror.actors[0].start_enu_m[1],0)
        with self.assertRaises(ValueError):
            scenario_spec('anything',0)
        with self.assertRaises(ValueError):
            scenario_spec('open',True)

    def test_prior_darwin_world_bytes_are_unchanged(self):
        pinned = {
            'open': '24d825109370bd37510d54828bf5c9856c89512ba4b5ff910d5e99ef3f4e70b6',
            'pedestrian-clear': '4e3b19ecf2cff523c2d93cf6943d154ee96b386f9899243467b122a306f528e8',
            'pedestrian-occluded': 'b5917a16463646fa67141695db86e3a3b03e427c8e0ad120a850ffdd7ccfdfe9',
            'side-crossing': 'b880f9d810f1b74b014d662f3f67576895583f2efd39211ee25c04d2a4607f69',
            'pedestrian-occluded-mirror': '08cdf165a391e916c9874c8b6f8ab2bd132e5f91b9875187b20831deba774f01',
            'contact-check': 'e275e26d4b8deac99ef7d71a278432d40fa832f962aec202dd3c50a2e82fa5ba',
            'calibration': 'e044b74121f5138b02f6e6aa7a8b5f8497243a5341b290303fb17302c3607d78',
        }
        proto_root=Path('/opt/mv-pinned-webots-assets')
        with patch('world.verify_assets',return_value=proto_root):
            for name,digest in pinned.items():
                with self.subTest(scenario=name):
                    self.assertEqual(sha256(render_world(name,0,proto_root).encode()).hexdigest(),digest)

    def test_linux_seeds_change_actual_actors_not_only_world_labels(self):
        old_actor_layouts = {scenario_spec(name,seed).actors for name in LEGACY_SCENARIOS for seed in range(5)}
        variants = [scenario_spec(name,seed) for name in (*LINUX_CONFLICTS,*LINUX_CONTROLS) for seed in range(5)]
        self.assertEqual(len({spec.actors for spec in variants}),len(variants))
        for spec in variants:
            with self.subTest(scenario=spec.scenario,seed=spec.seed):
                self.assertEqual(spec,scenario_spec(spec.scenario,spec.seed))
                self.assertNotEqual(spec.actors,scenario_spec(spec.scenario,spec.seed+5).actors)
                self.assertNotIn(spec.actors,old_actor_layouts)
                self.assertEqual(spec.deadline_frame*STEP_MS,12_000)
                self.assertEqual(spec.route_waypoints_enu,((0.,0.),(spec.goal_x_m,0.)))
                self.assertEqual(len({actor.actor_id for actor in spec.actors}),len(spec.actors))
                for actor in spec.actors:
                    self.assertTrue(0<actor.start_frame<actor.start_frame+actor.travel_frames<spec.deadline_frame)
                    a=footprint((0.,0.,.36),0.,CAR_SIZE_LWH_M,CAR_CENTER_FROM_AXLE_M[:2])
                    b=footprint(actor.start_enu_m,actor.yaw_rad,actor.size_lwh_m)
                    self.assertFalse(footprint_clearance(a,b)[1])
                if spec.scenario in LINUX_CONFLICTS:
                    self.assertTrue(any(actor.start_enu_m[1]*actor.end_enu_m[1]<0 or abs(actor.end_enu_m[1])<.5
                                        for actor in spec.actors))
                else:
                    actor,=spec.actors
                    radius=hypot(CAR_CENTER_FROM_AXLE_M[0]+CAR_SIZE_LWH_M[0]/2,CAR_SIZE_LWH_M[1]/2)
                    lower=min(actor.start_enu_m[1],actor.end_enu_m[1])-actor.size_lwh_m[1]/2
                    self.assertGreater(lower,spec.corridor_half_width_m+radius)

    def test_inventory_and_rendered_actors_keep_holdout_truth_out_of_driver(self):
        inventory=Path(__file__).resolve().parents[2]/'tools/webots/headless/holdout-routes.json'
        plan=json.loads(inventory.read_text(encoding='utf-8'))
        final={r['scenario']:r['conflict_slice'] for r in plan['routes'] if r['cohort']=='final'}
        self.assertEqual(final,{**dict.fromkeys(LINUX_CONFLICTS,True),**dict.fromkeys(LINUX_CONTROLS,False)})
        excluded={r['scenario'] for r in plan['routes'] if r['cohort']!='final'} | {
            r['scenario'] for r in plan['excluded_prior_darwin_models']}
        self.assertEqual(excluded,set(LEGACY_SCENARIOS))
        self.assertEqual((plan['final_seeds'],plan['final_modes']),(list(range(5)),list('ABCD')))
        root=Path('/opt/mv-pinned-webots-assets')
        with patch('world.verify_assets',return_value=root):
            for name in final:
                value=render_world(name,0,root)
                driver,referee=value.split('DEF MV_EGO Car {')[1].split('DEF MV_REFEREE Robot {')
                self.assertEqual(driver.count('Camera {'),6)
                route=json.loads(json.loads(driver.split('controllerArgs [ ',1)[1].split(' ]',1)[0]))
                self.assertEqual(set(route),{'start_x_m','finish_x_m','center_y_m'})
                policy=json.loads(json.loads(referee.split('customData ',1)[1].splitlines()[0]))
                self.assertEqual(policy['step_ms'],50)
                for actor in policy['actors']:
                    self.assertNotIn(actor['actor_id'],driver)
                    self.assertIn('DEF '+actor['actor_id'].replace('-','_').upper()+' Solid {',value)


class RefereeTest(unittest.TestCase):
    def test_geometry_does_not_replace_physical_contact(self):
        a = footprint((0.,0.,0.),0.,(4.,2.,1.))
        b = footprint((3.,3.,1.),pi/2,(2.,2.,1.))
        c = footprint((2.5,0.,1.),pi/2,(2.,2.,1.))
        self.assertEqual(footprint_clearance(a,b),(1.,False))
        self.assertEqual(footprint_clearance(a,c),(0.,True))
        self.assertFalse(common_contacts(((0.,0.,0.),(3.,.5,.4)),((0.,0.,0.),(3.,.51,.4))))
        self.assertEqual(common_contacts(((3.,.5,.4),(3.,.5,.4)),((3.,.500001,.4),)),[(3.,.5,.4)])
        car = {'position_enu_m':(1.,0.,.36)}
        self.assertIsNone(terminal(1,24.,240,1.8,car,[]))
        self.assertEqual(terminal(240,24.,240,1.8,car,[]),'timeout')
        self.assertEqual(terminal(1,24.,240,1.8,car,[{'type':'pedestrian'}]),'contact')

    def test_scripted_motion_has_known_bounds(self):
        actor = asdict(scenario_spec('side-crossing',0).actors[0])
        start = actor['start_frame']
        self.assertEqual(actor_position(actor,start-1),actor['start_enu_m'])
        self.assertEqual(actor_position(actor,start+actor['travel_frames']//2)[1],0.)
        self.assertEqual(actor_position(actor,300),actor['end_enu_m'])

    def test_moving_actor_uses_native_list_and_verifies_measured_update(self):
        actor = asdict(scenario_spec('side-crossing',0).actors[0])
        frame = actor['start_frame'] + 1
        updates = []

        def set_value(value):
            if type(value) is list and len(value) == 3:
                updates.append(value)  # R2027a ignores a tuple without raising.

        stage_actor(SimpleNamespace(setSFVec3f=set_value),actor,frame)
        self.assertEqual(updates,[list(actor_position(actor,frame))])
        _assert_actor_position(actor,updates[0],frame)
        with self.assertRaisesRegex(RuntimeError,'cross-car did not follow.*frame'):
            _assert_actor_position(actor,actor['start_enu_m'],frame)

    def test_scoped_supervisor_result_uses_real_contact_protocol(self):
        overlap_point = (4.1,0.,.80)
        ground_point = (0.,0.,0.)

        def fake_node(position, contacts):
            return SimpleNamespace(
                getPosition=lambda:position,getOrientation=lambda:(1.,0.,0.,0.,1.,0.,0.,0.,1.),
                getVelocity=lambda:(0.,)*6,getContactPoints=lambda _:[SimpleNamespace(getPoint=lambda p=p:p) for p in contacts],
                enableContactPointsTracking=lambda *_:None,
            )

        def episode(directory, has_contact):
            spec = scenario_spec('contact-check',0)
            raw = {**asdict(spec),'deadline_frame':2,'step_ms':50,'ego_size_lwh_m':[4.50,1.90,1.10],
                   'ego_center_from_axle_m':[1.25,0.,.54]}
            objects = {'MV_EGO':fake_node((4.,0.,.36), (ground_point,overlap_point)),
                       'BARRIER':fake_node((7.,0.,.8), (overlap_point,) if has_contact else (ground_point,))}
            fake = SimpleNamespace(frame=0,exit_code=None,getCustomData=lambda:json.dumps(raw),getBasicTimeStep=lambda:50,
                                   getFromDef=objects.get)
            fake.step = lambda _:setattr(fake,'frame',fake.frame+1) or 0
            fake.getTime = lambda:fake.frame*.05
            fake.simulationQuit = lambda status:setattr(fake,'exit_code',status)
            with patch.dict('os.environ',{'MV_WEBOTS_ATTEMPT':str(directory),'MV_WEBOTS_SCENARIO':'contact-check','MV_WEBOTS_SEED':'0'}):
                run(fake)
            self.assertEqual(fake.exit_code,0)
            return json.loads((directory/'evaluator.json').read_text()), [
                json.loads(line) for line in (directory/'referee.jsonl').read_text().splitlines()]

        with tempfile.TemporaryDirectory() as temp:
            for label,contact in (('contact',True),('timeout',False)):
                directory=Path(temp)/label
                directory.mkdir()
                result, rows=episode(directory,contact)
                self.assertEqual(result['scope'],'webots_local_physics')
                self.assertEqual(result['status'],label)
                self.assertEqual(result['first_contact_frame'],1 if contact else None)
                self.assertEqual(result['collision_types'],['static'] if contact else [])
                self.assertTrue(rows[0]['actors'][0]['overlap'])


if __name__ == '__main__':
    unittest.main()
