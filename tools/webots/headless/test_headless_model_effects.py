import importlib.util
from pathlib import Path


spec=importlib.util.spec_from_file_location('headless_model_effects',Path(__file__).with_name('model_effects.py'))
fx=importlib.util.module_from_spec(spec); spec.loader.exec_module(fx)


def arms():
    row={'status':'agent_failure','trace_status':'valid_trace','native_weights_verified':'True','referee_frames':'240',
         'valid_driver_frames':'240','transport_error_ticks':'0','wired_ticks':'24','worker_joined_ticks':'24',
         'classified_new_plan_ticks':'15'}
    return {('world',0,mode):dict(row) for mode in 'ABCD'}


def observations(prefix_ok):
    return {('world',0,f'{a}-{b}'):{'prefix_status':'verified' if prefix_ok or a!='D' else 'mismatch',
            'base_contact':'True','alternative_contact':'False','base_success':'False','alternative_success':'True',
            'contact_transition':'improved','success_transition':'improved'} for a,b in fx.COMPARISONS}


def test_transport_failure_cannot_create_a_measured_improvement():
    plan={'routes':[{'route_id':'world','tuning':False,'conflict_slice':True}], 'seeds':[0], 'secondary_family':[]}
    events=arms(); events['world',0,'D']['transport_error_ticks']='1'
    detail,est,loss=fx.evaluate(plan,events,observations(True))
    assert detail[0]['base_physical_outcome'] is True and detail[0]['alternative_physical_outcome'] is False
    assert detail[0]['admitted_for_model_effect'] is False
    assert est[0]['matched_pairs']==0 and 'transport_unqualified' in str(loss)
    assert next(r for r in est if r['comparison']=='B-A')['matched_pairs']==1


def test_wrong_prefix_censors_both_arms_without_erasing_raw_result():
    plan={'routes':[{'route_id':'world','tuning':False,'conflict_slice':True}], 'seeds':[0], 'secondary_family':[]}
    detail,est,loss=fx.evaluate(plan,arms(),observations(False))
    assert detail[0]['physical_transition']=='improved' and not detail[0]['admitted_for_model_effect']
    assert est[0]['matched_pairs']==0 and loss['common_prefix:mismatch']>=1
