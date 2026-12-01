"""Script only learned outputs; actual cameras, stereo, Veto and wire still run."""

from types import SimpleNamespace

import numpy as np

from hybrid_drive.contracts.trajectory import Pose2D
from hybrid_drive.experiments.hybrid_replay import CandidateEvidence
from hybrid_drive.experiments.object_time_hybrid import ObjectTimeHybrid, PreparedObjectTime, _ScoredObservation
from hybrid_drive.fast.forecast_proposals import ForecastObject, propose_from_forecast
from hybrid_drive.fast.scene_payload import FastScene, RoadEvidence, SceneGrid
from hybrid_drive.safety.timed_contact import measure_timed_contacts


class SceneDouble(ObjectTimeHybrid):
    def __init__(self, *, peer=(), status='no_pair_evidence', known=True, fast=(), rejected=None):
        super().__init__(None,None,None,None,None)
        self._actors=peer
        self._status=status
        self._known=known
        self._fast=fast
        self._rejected={} if rejected is None else rejected

    def prepare_fast(self, previous, current):
        ref=current.ego_to_world
        pose=Pose2D(float(ref[0,3]),float(ref[1,3]),0.)
        p=propose_from_forecast(current.snapshot_id,current.ref_time_us,pose,current.motion.vx_mps,self._fast,
                                initial_acceleration_mps2=current.motion.ax_mps2)
        grid=SceneGrid(-4.,-10.,1.,44,20)
        road=RoadEvidence(grid,np.ones((44,20)),np.zeros((44,20)),np.full((44,20),self._known,dtype=bool))
        scene=FastScene(current.snapshot_id,current.content_sha256,current.ref_time_us,self._fast,p.plan,road)
        out=SimpleNamespace(scene=scene,current_road=road,onroad_probability=.85)
        return PreparedObjectTime(previous,current,None,0,out,p.plan,current.motion)

    def _observe_prepared(self,ready,independent_pair):
        current=independent_pair()[1]
        assert current.snapshot_id==ready.current.snapshot_id
        plan=ready.plan
        shared=measure_timed_contacts(plan,ready.forecast.scene.boxes)
        peer=measure_timed_contacts(plan,self._actors)
        summary={'independent_status':self._status}
        return _ScoredObservation({c.candidate_id:CandidateEvidence(0.,None,None) for c in plan.candidates},None,
                                  shared,peer,frozenset(peer.actor_ids),frozenset(),None,
                                  frozenset(),frozenset(),summary,self._actors,self._rejected)


def friendly(*, rejected=None):
    far=ForecastObject('peer-support',(14.,3.,1.),(1.7,3.8,2.),0.,(0.,0.),.9)
    return SceneDouble(peer=(far,),status='pair_observed',rejected=rejected)


def pedestrian_in_peer():
    crossing=ForecastObject('peer',(4.01,-1.7,.85),(.3,.4,1.7),0.,(0.,6.8),.9)
    return SceneDouble(peer=(crossing,),status='pair_observed')
