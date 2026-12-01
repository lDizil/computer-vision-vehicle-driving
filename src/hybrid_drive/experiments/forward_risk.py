"""Experimental distant-risk queries. Long rollouts are never control candidates."""

from dataclasses import dataclass,replace
from math import cos,sin

import numpy as np
import torch

from hybrid_drive.contracts._validation import finite_real
from hybrid_drive.contracts.planning import Candidate
from hybrid_drive.contracts.trajectory import Trajectory
from hybrid_drive.experiments.forward_advisory import (
    CLEARANCE_MARGIN_M,CONTACT_MARGIN_M,ForecastEvent,world_track,
)
from hybrid_drive.experiments.camera_reobservation import bind_tracking_seed, localized_region
from hybrid_drive.experiments.hybrid_replay import _LIMITS
from hybrid_drive.experiments.live_hybrid import _same_capture
from hybrid_drive.neural.scene_bridge import _MAX_ACTORS
from hybrid_drive.safety.kinematics import check_kinematics
from hybrid_drive.safety.physical_track_agreement import _visible_height
from hybrid_drive.safety.timed_contact import measure_timed_contacts


EARLIEST_EVENT_S = 4.
FORECAST_HORIZON_S = 5.5


@dataclass(frozen=True)
class ForecastComputation:
    disposition: str
    event: ForecastEvent | None = None
    geometric_pairs: int = 0
    language_scored: bool = False

    def __post_init__(self):
        if (self.disposition=='issued')!=(self.event is not None) or (
                self.event is not None and
                (not isinstance(self.event,ForecastEvent) or not self.language_scored or self.geometric_pairs<1)):
            raise ValueError('An issued forecast requires a verified event and Slow score')


def hypothetical_extension(candidate: Candidate) -> Candidate:
    trajectory=candidate.trajectory
    num_samples=int(FORECAST_HORIZON_S/.5)
    if trajectory.interval_s!=.5 or not 2<=trajectory.num_poses<=num_samples:
        raise ValueError('Forward query expects the half-second candidate grid')
    poses=trajectory.poses
    endpoint=poses[-1]
    axis=np.array([cos(endpoint[2]),sin(endpoint[2])])
    terminal=max(0.,float((endpoint[:2]-poses[-2,:2])@axis))
    remaining=num_samples-trajectory.num_poses
    tail=np.repeat(endpoint[None,:],remaining,axis=0)
    tail[:,:2]+=np.arange(1,remaining+1)[:,None]*terminal*axis
    return Candidate(candidate.candidate_id,Trajectory(np.vstack((poses,tail)),.5))


class ForwardRiskEstimator:
    """Use a genuine independent camera observer and learned candidate readout.

    Beyond the training horizon, constant terminal motion is a hypothesis.
    Only a localized actor, a supported route point, and a consistent learned
    preference can publish a bounded event. Neither rollout is executable.
    """

    def __init__(self,model):
        self._model=model

    @torch.no_grad()
    def inspect(self,prepared,previous_high,current_high):
        _same_capture(prepared.previous,previous_high)
        _same_capture(prepared.current,current_high)
        if prepared.features.feature_maps._version!=prepared.feature_version:
            raise ValueError('Forecast must use the immutable prepared Fast features')
        eligible=tuple(c for c in prepared.plan.candidates if check_kinematics(c.trajectory,prepared.motion,_LIMITS).within_limits)
        if len(eligible)<2:
            return ForecastComputation('fewer_than_two_hypotheses')
        extended=replace(prepared.plan,plan_id=f'{prepared.plan.plan_id}-forward-query',
                         candidates=tuple(hypothetical_extension(c) for c in eligible))
        actors,_=self._model.observer.observe(previous_high,current_high)
        if not actors:
            return ForecastComputation('no_independent_motion')
        contacts=measure_timed_contacts(extended,actors)
        relevant=contacts.actors_for_token_budget(_MAX_ACTORS)
        source={a.object_id:a for a in actors}
        used=tuple(source[k] for k in relevant)
        pixels={a.object_id:pin for a in used if _visible_height(a) and (pin:=localized_region(a,current_high)) is not None}
        if not pixels:
            return ForecastComputation('no_localized_actor')
        lead=eligible[0].candidate_id
        road=prepared.forecast.scene.road
        main=extended.candidates[0].trajectory.poses
        geometry=[]
        for i,t in enumerate(contacts.times_s[1:],1):
            if t<EARLIEST_EVENT_S:
                continue
            cell=road.grid.index(*main[i-1,:2])
            if cell is None or not road.known[cell] or road.drivable[cell]<.5:
                continue
            for name in sorted(pixels):
                actor=contacts.actor_ids.index(name)
                row=contacts.gaps[0,actor]
                if row[i]>-CONTACT_MARGIN_M or (row[:i]<=0.).any():
                    continue
                stop=i+1
                while stop<len(row) and row[stop]<=0.:
                    stop+=1
                for j, candidate in enumerate(eligible[1:],1):
                    if (contacts.gaps[j,actor,i:stop]<CLEARANCE_MARGIN_M).any():
                        continue
                    comparison=contacts.compare(lead,candidate.candidate_id,frozenset(pixels))
                    if comparison.introduced or comparison.prolonged_initial_contact or comparison.deepened_contact:
                        continue
                    geometry.append((t,contacts.times_s[stop-1],name,candidate.candidate_id))
        if not geometry:
            return ForecastComputation('no_grounded_distant_divergence')
        # A long query uses the same visual features and road tensor, but
        # hypothesis paths and an actual independent box context.
        hypothesis=replace(prepared.forecast.scene,plan=extended,boxes=used)
        visible=self._model._actor_regions(prepared.features,hypothesis,prepared.current)
        grounded=[row for row in geometry if row[2] in visible]
        if not grounded:
            return ForecastComputation('actor_not_in_bridge',None,len(geometry))
        paths=tuple(c.candidate_id for c in eligible)
        margins=self._model._scores(prepared.features,hypothesis,paths)
        if prepared.features.feature_maps._version!=prepared.feature_version:
            raise ValueError('Forward review modified shared features')
        try:
            if not isinstance(margins,dict) or set(margins)!=set(paths):
                raise ValueError('The risk readout must cover the exact hypothesis paths')
            margins={key:finite_real(value,'forward risk score') for key,value in margins.items()}
        except ValueError:
            return ForecastComputation('invalid_slow_readout',None,len(geometry),True)
        for start,end,name,alternative in grounded:
            if margins[alternative]>=margins[lead]:
                continue
            t=prepared.plan.t_ref_s
            seed=bind_tracking_seed(pixels[name],current_high,prepared.current)
            event=ForecastEvent(
                t,prepared.current.content_sha256,current_high.content_sha256,prepared.plan.candidates_hash,
                prepared.current.rig_id,seed,t+start-.25,t+end+.25,world_track(source[name],current_high),
            )
            return ForecastComputation('issued',event,len(geometry),True)
        return ForecastComputation('slow_did_not_confirm_alternative',None,len(geometry),True)
