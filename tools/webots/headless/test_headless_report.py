"""Independent local fixture tests; actual episode outcomes are never asserted here."""

import csv
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.webots.headless.render_report import build


_A, _B, _C, _D = ('a'*64, 'b'*64, 'c'*64, 'd'*64)
_M = ('A','B','C','D')
_COMPARE = ('D-A','B-A','C-A','D-C','D-B')


def _json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _csv(path, values):
    with path.open('w',encoding='utf-8',newline='') as stream:
        out=csv.DictWriter(stream,fieldnames=list(values[0]))
        out.writeheader()
        out.writerows(values)


def _platform(r):
    execution={'scope':'webots_local_linux','source_revision':'a'*40,'renderer':'xvfb-mesa-llvmpipe',
               'renderer_provenance':'llvmpipe', 'display':':77','network':'none', 'renderer_image_id':f'sha256:{_A}',
               'model_image_id':f'sha256:{_B}', 'guest_machine':'aarch64','guest_kernel':'test',
               'execution_architecture':'linux/amd64','cpu_limits':{'renderer':2,'model':4},
               'memory_limits_gib':{'renderer':3,'model':8}, 'model_isolation':'offline',
               'private_leak':'/Users/fixture/should-not-be-published'}
    model={'schema':'mv-native-object-time-preflight-v1','status':'worker_factory_loaded','inference_run':False,
           'repository_head_note': execution['source_revision']+'+test','launch_manifest_sha256': _C,
           'mac_fast_component_mps':False, 'runtime':{'model_devices':dict.fromkeys(('bridge','dino','geometry_boxes',
              'geometry_road','independent_detector','pythia'),'cpu'),'model_device':'cpu','system':'Linux',
              'machine':'x86_64','linux_candidate':True,'python':'3.13.18','packages':{'torch':'2.8.0+cpu'}},
           'verified_model_assets':{f'model{i}':_D for i in range(7)},'verified_alignment_backbones':{'language':{},'vision':{}},
           'verified_sparse4d':{'checkpoint_sha256':_A}}
    x=_json(r/'execution.json',execution)
    y=_json(r/'model-preflight.json',model)
    return execution,x,y


def _staged(r, role, execution, *, seed=0, full=False):
    qualifier=role=='qualification-ad'
    modes=['A','D'] if qualifier else list(_M)
    rid='known-transfer' if qualifier else 'new-turn'
    scenario=rid
    stand={'system':'Linux','local_renderer':'xvfb-mesa-llvmpipe','episode_purpose':role,
           'time_profile':'lockstep_step_owned','machine':'x86_64'}
    plan={'schema_version':1,'scope':'webots_local','profile':'dev' if qualifier else 'final',
          'stand':stand,'seeds':[seed],'routes':[{'route_id':rid,'scenario':scenario,'tuning':qualifier,'conflict_slice':True}],
          'modes':modes,'planned_episodes':len(modes),'bindings':{'headless_execution':{'profile':execution}},
          'files':{'worker_manifest':{'sha256':_C}}}
    sha=_json(r/'runs'/role/'manifest.json',plan)
    _json(r/'runs'/role/'manifest-integrity.json',{'manifest_sha256':sha})
    inventory={}
    terminal={'A':('agent_failure',True,False,'contact'), 'B':('completed',False,True,'goal'),
              'C':('agent_failure',False,False,'timeout'),'D':('completed',False,True,'goal')}
    for mode in modes:
        state=terminal[mode] if full or mode in ('A','D') else ('missing',None,None,'')
        status,contact,success,reason=state
        inventory[mode]={'route_id':rid,'scenario':scenario,'seed':seed,'mode':mode,'status':status,
                         'tuning':qualifier,'conflict_slice':True,'contact':contact,'success':success,
                         'terminal_reason':reason,'progress_m':13. if reason else '', 'route_length_m':24. if reason else ''}
    pairs=[]
    for name in ['D-A'] if qualifier else _COMPARE:
        a,b=name.split('-')
        alt,base=(inventory[k] for k in (a,b))
        both=all(p['contact'] is not None for p in (alt,base))
        pair={'route_id':rid,'seed':seed,'comparison':name,'base_mode':b,'alternative_mode':a,'base_status':base['status'],
              'alternative_status':alt['status'],'prefix_status':'verified' if both else 'unavailable',
              'known_applied_commands_differ':True if both else None,'first_differing_frame':21 if both else None}
        for endpoint in ('contact','success'):
            l,u=base[endpoint],alt[endpoint]; pair['base_'+endpoint]=l; pair['alternative_'+endpoint]=u
            pair[endpoint+'_transition']=('outcome_unavailable' if not both else
                  'outcome_unchanged_control_changed' if l==u else 'improved' if u==(endpoint=='success') else 'worsened')
        pairs.append(pair)
    metrics=[]
    for arm,row in inventory.items():
        for group in (None,seed):
            metrics.append({'mode':arm,'seed':group,'scenario_seed_episodes_planned':1,
                 'episodes_with_referee_outcome':int(row['success'] is not None),'with_contact':int(row['contact'] is True),
                 'successful':int(row['success'] is True),'native_model_verified_episodes':int(row['success'] is not None)})
    estimates=[]
    no_end={'lower':0.,'upper':None,'upper_unbounded':True,'lower_unbounded':False}
    if not qualifier:
        for pair in pairs:
            covered=int(pair['prefix_status']=='verified')
            for endpoint in ('contact','success'):
                base,alt=(pair[f'{side}_{endpoint}'] for side in ('base','alternative'))
                new=sum(1 for val in (alt,) if val is True and covered)
                old=sum(1 for val in (base,) if val is True and covered)
                t=pair[endpoint+'_transition']
                estimates.append({'comparison':pair['comparison'],'endpoint':endpoint,'planned_pairs':1,
                    'matched_pairs':covered,'verified_prefixes':covered,'paired_routes':covered,'base_events':old,
                    'alternative_events':new, 'difference_pp':(new-old)*100. if covered else None,
                    'ratio':new/old if endpoint=='contact' and old else None,
                    'difference_ci95_pp':None,'ratio_ci95':no_end if endpoint=='contact' and old else None,
                    'pairs_better_base':int(t=='worsened'),'pairs_better_alternative':int(t=='improved'),
                    'transitions':{t:1},'excluded_by_reason':{} if covered else {'base:missing;alternative:missing':1}})
    coverage=dict.fromkeys(('completed','agent_failure','technical_failure','incomplete','invalid','missing'),0)
    for item in inventory.values():
        coverage[item['status']]+=1
    observed=len(modes)-coverage['missing']
    coverage.update(planned=len(modes),with_terminal_referee_outcome=observed,attempts=observed)
    summary={'schema_version':1,'scope':'webots_local','profile':plan['profile'],'manifest_sha256':sha,'stand':stand,
             'planned_seeds':[seed],'coverage':coverage,'mode_metrics':metrics,'paired':estimates,'criteria':[]}
    directory=r/f'{role}-analysis'
    _json(directory/'summary.json',summary)
    for name,rows in [('episodes',list(inventory.values())),('mode-metrics',metrics),('pairs',pairs)]:
        _csv(directory/(name+'.csv'),rows)
    return summary


class HeadlessReportTest(unittest.TestCase):
    def test_partial_rollup_qualification_and_no_network(self):
        with TemporaryDirectory() as work:
            r=Path(work)
            platform, _a, _b = _platform(r)
            _staged(r,'qualification-ad',platform,seed=73)
            _staged(r,'final',platform)
            html, md = (p.read_text(encoding='utf-8') for p in build(r,r/'view'))
            self.assertIn('Подтверждённые исходы: 2 из 4',md)
            self.assertIn('Квалификация A/D',md)
            self.assertIn('есть',md.casefold())
            self.assertIn('2/2 исходов',md)
            for label in ('D−A','B−A','C−A','D−C','D−B'):
                self.assertIn(label,html)
            self.assertIn('[0; +∞]',html)
            self.assertNotIn('/Users/fixture',html)
            self.assertNotIn('Darwin — отдельная',html)
            self.assertIn('0/4 400',html)
            self.assertIn('не измерено',md)
            parser=HTMLParser()
            parser.feed(html)
            self.assertNotIn('<script',html)
            self.assertNotIn('http://',html)

    def test_empty_report_has_missing_evidence_and_no_fake_outcomes(self):
        with TemporaryDirectory() as work:
            r=Path(work)
            _h,m=build(r,r/'view')
            txt=m.read_text()
            self.assertIn('не найдено описание execution.json',txt.casefold())
            self.assertIn('не измерено',txt)
            self.assertNotIn('0 из 0',txt)
            self.assertIn('Ветви на 2,5 с: нет артефакта',txt)

    def test_nonmatching_and_unbound_evidence_fail_closed(self):
        with TemporaryDirectory() as work:
            r=Path(work)
            platform,_x,_y=_platform(r)
            _staged(r,'final',platform)
            path=r/'runs'/'final'/'manifest.json'
            path.write_text(path.read_text()+' ',encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Контрольная сумма|контрольная сумма'):
                build(r,r/'view')
            plan = json.loads(path.read_text())
            plan['stand']['system']='Darwin'
            digest=_json(path,plan)
            _json(path.with_name('manifest-integrity.json'),{'manifest_sha256':digest})
            with self.assertRaisesRegex(ValueError, 'Linux/Webots'):
                build(r,r/'view')

    def test_csv_counts_and_runtime_provenance(self):
        with TemporaryDirectory() as work:
            r=Path(work)
            platform,x,y=_platform(r)
            _staged(r,'final',platform,full=True)
            timed={'arms':[{'mode':'D','timing_profile':{'qualification':'lockstep_or_unclassified'},
                   'counts':{'main_input_ticks':200},'slow_launches_per_all_input_ticks':{'numerator':0,'denominator':200},
                   'local_threshold_scout':{'slow_launch_fraction':{'status':'met_locally','value':0}}}]}
            digest=_json(r/'timing'/'runtime-summary.json',timed)
            _json(r/'timing'/'provenance.json',{'scope':'webots_local_linux','execution_sha256':x,
                                              'model_preflight_sha256':y,'report_sha256':digest})
            md=build(r,r/'view')[1].read_text()
            self.assertIn('Доля запусков Slow по всем входным кадрам | ≤ 15 % | 0 | 200 | нет квалифицированного замера',md)
            table=r/'final-analysis'/'mode-metrics.csv'
            content=table.read_text()
            table.write_text(content.replace('B,,1,1,0,1,1','B,,1,1,0,9,1'),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'не совпали'):
                build(r,r/'second')

    def test_prior_is_explicit_and_never_used_for_linux(self):
        with TemporaryDirectory() as work:
            r=Path(work)
            prior=r/'prior.json'
            _json(prior,{'scope':'webots_local','stand':{'system':'Darwin'},
                         'coverage':{'with_terminal_referee_outcome':12,'planned':60}})
            md=build(r,r/'view',prior)[1].read_text()
            self.assertIn('Предыдущие проезды Darwin — отдельная выборка',md)
            self.assertIn('12/60',md)
            self.assertIn('Независимый итоговый вывод пока не сформирован',md)

    def test_separate_checkouts_do_not_pool_and_sensor_replay_stays_proxy(self):
        with TemporaryDirectory() as work:
            r=Path(work)
            old,present = r/'qualification',r/'holdout'
            q,_x,_y=_platform(old)
            p,_i,_j=_platform(present)
            q['source_revision']='2'*40
            worker = json.loads((old/'model-preflight.json').read_text())
            worker['repository_head_note']=q['source_revision']
            _json(old/'execution.json',q)
            _json(old/'model-preflight.json',worker)
            _staged(old,'qualification-ad',q,seed=73)
            _staged(present,'final',p,full=True)
            arms=[]
            for mode in ('A','D'):
                arms.append({'profile':{'mode':mode,'workload_sha256':_A,'fast_model_sha256':_C,'trace_sha256':_D,
                        'worker_log_sha256':_D,'independent_tick':True,'wait_for_slow':False,'real_models_verified':True,
                        'execution_environment':{'execution_sha256':_i}},'counts':{'main_input_ticks':200},
                    'metrics':{'slow_launched_per_input':{'numerator':10,'denominator':200}},
                    'proxy_only':{'fast_banks_ready':1,'worker_received_frames':12,'nominal_input_frames':200,
                                  'new_fast_proxy_publications':1,'observed_late_replies':3,
                                  'worker_completed_within_300ms_per_launch':{'numerator':0,'denominator':10}}})
            timing={'scope':'webots_headless_independent_sensor_workload','arms':arms,'qualifying_comparison':True,
                    'physical_actuator_evidence':False,'criteria':{'slow_launch_fraction':{'status':'met','observed':.05}}}
            _json(present/'timing'/'runtime-summary.json',timing)
            html,md=(p.read_text() for p in build(present,r/'view',qualification_evidence=old))
            self.assertIn('Подтверждённые исходы: 4 из 4',html)
            self.assertIn('финальная серия использует другую ревизию',md)
            self.assertIn('Контрольные суммы обеих групп весов совпали',md)
            self.assertIn('реплей привязан',md.casefold())
            self.assertIn('Новые прокси-команды',md)
            self.assertIn('≤ 15 % | 5 | 200 | нет квалифицированного замера',md)
            self.assertNotIn('6 из 6',md)
            arms[0]['profile']['fast_model_sha256']=_A
            _json(present/'timing'/'runtime-summary.json',timing)
            with self.assertRaisesRegex(ValueError,'не связан'):
                build(present,r/'bad',qualification_evidence=old)
