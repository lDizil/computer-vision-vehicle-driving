from dataclasses import replace
from math import pi

import numpy as np
import pytest

from hybrid_drive.contracts.motion import EgoMotion
from hybrid_drive.contracts.planning import Candidate, CandidateSet
from hybrid_drive.contracts.slow import RiskStatus, SlowRequest
from hybrid_drive.contracts.trajectory import Pose2D, Trajectory
from hybrid_drive.experiments.hybrid_replay import CandidateEvidence
from hybrid_drive.experiments.object_time_hybrid import compare_timed_paths
from hybrid_drive.fast.forecast_proposals import ForecastObject
from hybrid_drive.safety.timed_contact import measure_timed_contacts
from hybrid_drive.safety.timed_veto import ground_timed_alternatives


def actor(name, x, y=0., vx=0., vy=0.):
    return ForecastObject(name,(x,y,1.),(1.,2.,2.),0.,(vx,vy),.9)


def path(name, xs):
    return Candidate(name,Trajectory([(x,0.,0.) for x in xs],.5))


@pytest.fixture
def roads():
    return CandidateSet('road-plan','capture',7.,Pose2D(0.,0.,0.),(
        path('maintain',(3.,6.,9.,12.,15.)),
        path('brake',(2.625,4.5,5.625,6.,6.)),
    ))


def request(plan):
    return SlowRequest('test-request',plan,0.,2.,plan.t_ref_s,'two-sources')


def test_common_initial_contact_is_neither_future_support_nor_unavoidable(roads):
    contacts = measure_timed_contacts(roads,(actor('leaving',2.,vy=12.),))
    names = ('maintain','brake')
    visible = frozenset({'leaving'})
    contrast = contacts.compare('maintain','brake',visible)
    assert contrast.initial_overlap_actors == ('leaving',)
    assert contrast.removed is None and contrast.introduced is None and not contrast.supports_switch
    assert contacts.common_future_contacts(names,visible) == frozenset()
    audit = ground_timed_alternatives(request(roads),names,names[::-1],contacts,contacts,visible,frozenset())
    assert audit.disposition == 'no_grounded_switch'
    assert audit.result.vetoed_candidate_ids == ()


def test_object_and_future_time_ground_one_specific_veto(roads):
    separate = measure_timed_contacts(roads,(actor('obstacle',14.),actor('leaving',2.,vy=12.)))
    shared = measure_timed_contacts(roads,(actor('no-conflict',33.),))
    names = ('maintain','brake')
    audit = ground_timed_alternatives(request(roads),names,names[::-1],shared,separate,
                                    frozenset({'obstacle'}),frozenset())
    witness = audit.ranked_alternatives[0].pairs[0].independent.removed
    assert audit.disposition=='applied' and audit.result.vetoed_candidate_ids == ('maintain',)
    assert witness.actor_id=='obstacle' and witness.t_s==2.
    assert witness.before_gap_m<=0.<witness.alternative_gap_m
    assert 'obstacle' in audit.result.explanation


def test_a_missing_visual_actor_cannot_supply_positive_evidence(roads):
    evidence = measure_timed_contacts(roads,(actor('not_in_the_language_context',14.),))
    verdict = ground_timed_alternatives(request(roads),('maintain','brake'),('brake','maintain'),evidence,evidence,
                                      frozenset(),frozenset())
    assert verdict.ranked_alternatives[0].verdict=='independent_support_missing'
    assert verdict.result.status is RiskStatus.UNKNOWN


def test_different_object_at_future_sample_invalidates_otherwise_beneficial_switch(roads):
    alternate = Candidate('pass',Trajectory([[2.,0.,0.],[4.,1.,0.],[6.,3.,0.],[8.,4.,0.],[10.,4.,0.]],.5))
    plan = replace(roads,candidates=(roads.candidates[0],alternate))
    measured = measure_timed_contacts(plan,(actor('lead',14.),actor('side',10.,4.)))
    compare = measured.compare('maintain','pass',frozenset({'lead','side'}))
    assert compare.removed.actor_id=='lead'
    assert compare.introduced.actor_id=='side'
    verdict = ground_timed_alternatives(request(plan),('maintain','pass'),('pass','maintain'),measured,measured,
                                      frozenset({'lead','side'}),frozenset())
    assert verdict.ranked_alternatives[0].verdict=='fast_new_contact'
    assert verdict.result.status is RiskStatus.UNKNOWN


def test_no_supported_path_requires_matching_future_contact_from_both_sources(roads):
    fast = measure_timed_contacts(roads,(actor('fast-box',8.),))
    peer = measure_timed_contacts(roads,(actor('peer-box',8.),))
    names = ('maintain','brake')
    audit = ground_timed_alternatives(request(roads),names,names,fast,peer,frozenset({'peer-box'}),frozenset())
    assert audit.disposition=='no_supported_path'
    assert audit.unavoidable_future_times_s == (1.,1.5)
    stale = measure_timed_contacts(replace(roads, t_ref_s=8.), (actor('peer-box',8.),))
    audit = ground_timed_alternatives(request(roads),names,names,fast,stale,frozenset({'peer-box'}),frozenset())
    assert audit.disposition=='wrong_scene'


def test_curved_path_uses_ego_axes_at_the_actual_pose():
    plan = CandidateSet('curve','capture',1.,Pose2D(0.,0.,0.),(
        Candidate('straight',Trajectory([[4.,0.,0.]],.5)),
        Candidate('turned',Trajectory([[4.,0.,pi/2]],.5)),
    ))
    table = measure_timed_contacts(plan,(actor('ahead',7.),))
    assert table.times_s==(0.,.5)
    assert not table.gaps.flags.writeable
    # The y axis gives the shallower overlap (-1.45 m) for the straight pose.
    np.testing.assert_allclose(table.gaps[:,0,:],[[2.5,-1.45],[2.5,1.05]],atol=1e-12)


def test_much_deeper_overlap_later_contradicts_an_early_relative_gain(roads):
    plan = replace(roads,candidates=(path('maintain',(3.,6.,9.,12.,15.)), path('brake',(2.8,5.4,8.2,11.2,14.))))
    shared = measure_timed_contacts(plan,())
    speed = (13.01-10.9)/1.5
    peer = measure_timed_contacts(plan,(actor('moving',10.9-speed,vx=speed),))
    names = ('maintain','brake')
    audit = ground_timed_alternatives(request(plan),names,names[::-1],shared,peer,frozenset({'moving'}),frozenset())
    pair = audit.ranked_alternatives[0].pairs[0].independent
    assert pair.increased_gap.t_s == 1.
    assert pair.introduced is None and pair.deepened_contact.t_s == 2.5
    assert audit.ranked_alternatives[0].verdict == 'independent_deeper_contact'
    assert audit.result.status is RiskStatus.UNKNOWN


def test_both_contexts_participate_before_veto_without_changing_the_old_baseline():
    plan = CandidateSet('alternatives','capture',1.,Pose2D(0.,0.,0.),(
        path('maintain',(3.,6.,9.,12.,15.)),path('ease',(2.875,5.5,7.875,10.,11.875)),
        path('brake',(2.625,4.5,5.625,6.,6.)),
    ))
    empty = measure_timed_contacts(plan,())
    visible = measure_timed_contacts(plan,(actor('obstacle',14.),))
    motion = EgoMotion(6.,0.,0.,0.)
    original = {key:CandidateEvidence(i,None,None) for i,key in enumerate(('maintain','brake','ease'))}
    dual = compare_timed_paths(plan,motion,original,{'brake':0.,'ease':1.,'maintain':2.},empty,visible,
                              frozenset({'obstacle'}),frozenset())
    assert dual['arms']['fast']['selected_id'] == dual['arms']['original_slow']['selected_id'] == 'maintain'
    assert dual['arms']['dual_slow_unchecked']['selected_id']=='brake'
    assert set(dual['arms']['timed_hybrid']['applied_veto_ids']) == {'maintain','ease'}
    assert dual['arms']['timed_hybrid']['selected_id']=='brake'
