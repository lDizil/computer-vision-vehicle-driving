from dataclasses import replace
from math import pi

import numpy as np
import pytest

from hybrid_drive.contracts.motion import EgoMotion
from hybrid_drive.contracts.planning import Candidate, CandidateSet
from hybrid_drive.contracts.sensors import CameraSnapshot, SURROUND_ORDER, SurroundView
from hybrid_drive.contracts.slow import RiskStatus, SlowRequest
from hybrid_drive.contracts.trajectory import Pose2D, Trajectory
from hybrid_drive.experiments.hybrid_replay import CandidateEvidence
from hybrid_drive.experiments.object_time_hybrid import _ScoredObservation, compare_timed_paths
from hybrid_drive.fast.forecast_proposals import ForecastObject
from hybrid_drive.geometry.camera import CameraCalibration
from hybrid_drive.safety.physical_track_agreement import match_observed_tracks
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


def camera_evidence(plan, *, blank=None):
    yy,xx=np.indices((60,80))
    rgb=np.stack((60+2*xx,40+2*yy,xx+yy),axis=-1).astype(np.uint8)
    if blank is not None:
        rgb[:]=blank
    cams=('CAM_F0','CAM_L0','CAM_R0','CAM_L2','CAM_R2','CAM_B0')
    views=tuple(SurroundView(direction,CameraCalibration(cam,80,60,((60,0,40),(0,60,30),(0,0,1)),np.eye(4)),rgb)
                for direction,cam in zip(SURROUND_ORDER,cams,strict=True))
    return CameraSnapshot(plan.snapshot_id,round(plan.t_ref_s*1e6),np.eye(4),None,views,rig_id='test-rig')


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
    shared_actors=(actor('fast-box',8.),)
    independent_actors=(actor('peer-box',8.),)
    fast = measure_timed_contacts(roads,shared_actors)
    peer = measure_timed_contacts(roads,independent_actors)
    names = ('maintain','brake')
    pixels=('CAM_F0',(.3,.3,.5,.5))
    agreement=match_observed_tracks(fast,peer,shared_actors,independent_actors,
                                    {'fast-box':pixels},{'peer-box':pixels},snapshot=camera_evidence(roads))
    audit = ground_timed_alternatives(request(roads),names,names,fast,peer,frozenset({'peer-box'}),frozenset(),agreement=agreement)
    assert audit.disposition=='no_supported_path'
    assert audit.unavoidable_future_times_s == (1.,1.5)
    assert audit.blocking_witnesses[0].shared_actor_id=='fast-box'
    assert audit.blocking_witnesses[0].independent_actor_id=='peer-box'
    assert len(audit.blocking_witnesses[0].roi_rgb_sha256)==64
    false_hint=ground_timed_alternatives(request(roads),names,names,fast,peer,frozenset({'peer-box'}),frozenset(),
                        agreement=agreement,unlocalized_shared=frozenset({'fast-box'}))
    assert false_hint.disposition=='wrong_scene'
    stale = measure_timed_contacts(replace(roads, t_ref_s=8.), (actor('peer-box',8.),))
    audit = ground_timed_alternatives(request(roads),names,names,fast,stale,frozenset({'peer-box'}),frozenset(),agreement=agreement)
    assert audit.disposition=='wrong_scene'


@pytest.mark.parametrize(('other','pixels'), [
    (actor('peer-box',8.,-1.),('CAM_F0',(.3,.3,.5,.5))),
    (actor('peer-box',8.),('CAM_R0',(.3,.3,.5,.5))),
    (actor('peer-box',8.,vx=.9),('CAM_F0',(.3,.3,.5,.5))),
])
def test_common_timestamp_is_not_proof_all_candidates_are_blocked(roads,other,pixels):
    orig=(actor('fast-box',8.),)
    adj=(other,)
    fast,peer=measure_timed_contacts(roads,orig),measure_timed_contacts(roads,adj)
    agreement=match_observed_tracks(fast,peer,orig,adj,{'fast-box':('CAM_F0',(.3,.3,.5,.5))},{'peer-box':pixels},
                                    snapshot=camera_evidence(roads))
    names=('maintain','brake')
    audit=ground_timed_alternatives(request(roads),names,names,fast,peer,frozenset({'peer-box'}),frozenset(),agreement=agreement)
    assert audit.disposition=='no_switch'
    assert audit.result.status is RiskStatus.UNKNOWN
    assert audit.unlinked_common_times_s
    assert not audit.blocking_witnesses


def test_ambiguous_nearby_actors_or_reused_ids_cannot_certify_path_loss(roads):
    shared=(actor('fast-box',8.),)
    peer=(actor('peer-a',8.),actor('peer-b',8.,.1))
    a,b=measure_timed_contacts(roads,shared),measure_timed_contacts(roads,peer)
    pixels=('CAM_F0',(.3,.3,.5,.5))
    only_one_roi={'peer-a':pixels,'peer-b':('CAM_L0',pixels[1])}
    ambiguity=match_observed_tracks(a,b,shared,peer,{'fast-box':pixels},only_one_roi,snapshot=camera_evidence(roads))
    assert not ambiguity.matches
    with pytest.raises(ValueError,match='substitute actors'):
        match_observed_tracks(a,b,(actor('fast-box',19.),),peer,{'fast-box':pixels},only_one_roi,snapshot=camera_evidence(roads))


@pytest.mark.parametrize(('height','blank'), [(1.,0),(1.,96),(6.,None)])
def test_white_or_black_areas_and_overhead_objects_do_not_block_any_paths(roads,height,blank):
    start=(replace(actor('shared',8.),center_xyz=(8.,0.,height)),)
    other=(replace(actor('peer',8.),center_xyz=(8.,0.,height)),)
    a,b=measure_timed_contacts(roads,start),measure_timed_contacts(roads,other)
    roi=('CAM_F0',(.3,.3,.5,.5))
    agreement=match_observed_tracks(a,b,start,other,{'shared':roi},{'peer':roi},snapshot=camera_evidence(roads,blank=blank))
    order=('maintain','brake')
    audit=ground_timed_alternatives(request(roads),order,order,a,b,frozenset({'peer'}),frozenset(),agreement=agreement)
    assert audit.unlinked_common_times_s
    assert not audit.blocking_witnesses
    assert audit.result.status is RiskStatus.UNKNOWN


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
    assert dual['arms']['timed_hybrid']['applied_veto_ids'] == ['maintain']
    assert dual['arms']['timed_hybrid']['selected_id']=='brake'
    assert dual['counterfactual']['result']['preferred_candidate_id']=='brake'


def test_single_context_can_offer_an_alternative_but_cannot_apply_it_alone():
    plan=CandidateSet('alternatives','capture',1.,Pose2D(0.,0.,0.),(
        path('maintain',(3.,6.,9.,12.,15.)),path('brake',(2.625,4.5,5.625,6.,6.)),
    ))
    no_actors=measure_timed_contacts(plan,())
    peer=measure_timed_contacts(plan,(actor('visible-car',14.),))
    base={'maintain':CandidateEvidence(1.,None,None),'brake':CandidateEvidence(0.,None,None)}
    peer_scores={'maintain':0.,'brake':1.}
    motion=EgoMotion(6.,0.,0.,0.)
    described=compare_timed_paths(plan,motion,base,peer_scores,no_actors,peer,frozenset({'visible-car'}),frozenset())
    assert described['arms']['dual_slow_unchecked']['selected_id']=='maintain'
    assert described['arms']['timed_hybrid']['selected_id']=='brake'
    visible = frozenset({'visible-car'})
    observation = _ScoredObservation(base, peer_scores, no_actors, peer, visible, frozenset(),
                                     None, frozenset(), frozenset(), {}, (), None)
    prepared = compare_timed_paths(plan, motion, base, peer_scores, no_actors, peer, visible, frozenset(),
                                   observation=observation)
    assert prepared['audited_order'] == described['audited_order']
    assert prepared['arms']['timed_hybrid']['selected_id'] == 'brake'
    withheld=compare_timed_paths(plan,motion,base,peer_scores,no_actors,no_actors,frozenset(),frozenset())
    assert withheld['arms']['timed_hybrid']['selected_id']=='maintain'


def test_unresolved_initial_overlap_is_not_a_new_entry_or_positive_support():
    plan=CandidateSet('episode','capture',1.,Pose2D(0.,0.,0.),(
        path('maintain',(2.,4.,6.,8.,10.)),path('brake',(1.,2.,2.,3.,5.)),path('reentry',(5.,1.,1.,4.,8.)),
    ))
    table=measure_timed_contacts(plan,(actor('existing',2.),))
    visible=frozenset({'existing'})
    observed=table.compare('maintain','brake',visible)
    assert observed.introduced is None
    assert observed.prolonged_initial_contact.t_s==1.5
    pending=table.compare('maintain','brake',visible,unlocalized_at_anchor=visible)
    assert pending.introduced is None and pending.prolonged_initial_contact is None
    assert pending.unresolved_initial_contact is not None
    assert table.compare('brake','maintain',visible,unlocalized_at_anchor=visible).supports_switch is False
    repeat=table.compare('maintain','reentry',visible,unlocalized_at_anchor=visible)
    assert repeat.introduced is not None
    assert table.residual_risk('maintain',visible,visible)==table.residual_risk('brake',visible,visible)==(0,0.)
    assert table.residual_risk('reentry',visible,visible)[0]>0


def test_veto_compares_residual_risk_after_the_first_supported_alternative():
    plan=CandidateSet('portfolio','capture',1.,Pose2D(0.,0.,0.),(
        path('lead',(3.,6.,9.,12.,15.)),path('partial',(2.5,5.,7.5,9.,10.5)),path('clear',(2.625,4.5,5.625,6.,6.)),
    ))
    ahead=(actor('observed-car',14.),)
    measured=measure_timed_contacts(plan,ahead)
    audit=ground_timed_alternatives(request(plan),('lead','partial','clear'),('partial','clear','lead'),
                                  measured,measured,frozenset({'observed-car'}),frozenset())
    evaluated={a.candidate_id:a for a in audit.ranked_alternatives}
    assert set(evaluated)=={'partial','clear'}
    assert all(a.verdict=='supported' for a in evaluated.values())
    assert evaluated['partial'].residual_risk[1][0]==1
    assert evaluated['clear'].residual_risk[1][0]==0
    assert audit.result.preferred_candidate_id=='clear'
    assert audit.result.vetoed_candidate_ids==('lead',)
