"""Actor- and time-resolved sampled footprint evidence for a bound plan."""

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json

import numpy as np

from hybrid_drive.contracts.planning import CandidateSet
from hybrid_drive.fast.forecast_proposals import (
    _EGO_FRONT_M, _EGO_REAR_M, _EGO_WIDTH_M, _SCORE_SUBSTEPS, _TOUCH_TOL_M, _ordered_objects,
)


@dataclass(frozen=True)
class ContactWitness:
    actor_id: str
    t_s: float
    before_gap_m: float
    alternative_gap_m: float


@dataclass(frozen=True)
class ContactContrast:
    introduced: ContactWitness | None
    removed: ContactWitness | None
    increased_gap: ContactWitness | None
    deepened_contact: ContactWitness | None
    initial_overlap_actors: tuple[str, ...]
    prolonged_initial_contact: ContactWitness | None
    unresolved_initial_contact: ContactWitness | None

    @property
    def supports_switch(self) -> bool:
        return self.removed is not None or self.increased_gap is not None


@dataclass(frozen=True, eq=False)
class TimedContacts:
    snapshot_id: str
    plan_sha256: str
    ref_time_s: float
    candidate_ids: tuple[str, ...]
    actor_ids: tuple[str, ...]
    actors_sha256: str
    times_s: tuple[float, ...]
    _samples: bytes = field(repr=False)

    @property
    def gaps(self) -> np.ndarray:
        return np.frombuffer(self._samples, dtype='<f8').reshape(
            len(self.candidate_ids), len(self.actor_ids), len(self.times_s),
        )

    def matches(self, plan: CandidateSet) -> bool:
        trajectory = plan.candidates[0].trajectory
        return (self.snapshot_id, self.plan_sha256, self.ref_time_s, self.candidate_ids) == (
            plan.snapshot_id, plan.candidates_hash, plan.t_ref_s, tuple(c.candidate_id for c in plan.candidates)
        ) and self.times_s in (tuple(np.r_[0., trajectory.times_s]), tuple(_dense_times(trajectory)))

    def compare(self, before_id: str, alternative_id: str, visible: frozenset[str], *,
                unlocalized_at_anchor: frozenset[str] = frozenset()) -> ContactContrast:
        """Use the same actor at the same future instant in both trajectories.

        Only vision-supported actors may justify a change. A predicted new
        contact with any measured actor contradicts the change. The common
        current footprint does not discriminate alternatives.
        """
        before, alternative = self.gaps[[self.candidate_ids.index(before_id), self.candidate_ids.index(alternative_id)]]
        b, a = before[:,1:], alternative[:,1:]
        visual = np.array([actor in visible for actor in self.actor_ids], dtype=bool)[:,None]
        initial = tuple(actor for actor,gap in zip(self.actor_ids,before[:,0],strict=True) if gap<=0.)
        if not unlocalized_at_anchor<=set(initial):
            raise ValueError('Only a demonstrated overlap at the common anchor may be unresolved')
        unlocalized = np.array([actor in unlocalized_at_anchor for actor in self.actor_ids],dtype=bool)[:,None]
        continuing = np.logical_and.accumulate(alternative<=0.,axis=1)[:,1:]
        adverse = (b>0.) & (a<=0.)
        unresolved = continuing & unlocalized
        return ContactContrast(
            self._first(adverse & ~continuing, b, a),
            self._first((b<=0.) & (a>0.) & visual & ~unlocalized, b, a),
            self._first((b>0.) & (b<=1.) & (a-b>=.5) & visual & ~unlocalized, b, a),
            self._first((b<=0.) & (a<=0.) & (b-a>=.5) & ~unresolved, b, a),
            initial,
            self._first(adverse & continuing & ~unlocalized,b,a),
            self._first((adverse | ((b<=0.) & (b-a>=.5))) & unresolved,b,a),
        )

    def common_future_contacts(self, candidate_ids: tuple[str, ...], visible: frozenset[str]) -> frozenset[float]:
        if not candidate_ids:
            return frozenset()
        selected = self.gaps[[self.candidate_ids.index(name) for name in candidate_ids],:,1:]
        visual = np.array([name in visible for name in self.actor_ids],dtype=bool)[:,None]
        common = ((selected<=0.).all(axis=0)&visual).any(axis=0)
        return frozenset(t for t,contact in zip(self.times_s[1:],common,strict=True) if contact)

    def residual_risk(self,candidate_id: str,visible: frozenset[str],unlocalized_at_anchor: frozenset[str]) -> tuple[int,float]:
        """Ordered sampled risk on the same actor set, not a safety certificate."""
        gaps=self.gaps[self.candidate_ids.index(candidate_id)]
        observed=np.array([name in visible for name in self.actor_ids],dtype=bool)[:,None]
        uncertain=np.array([name in unlocalized_at_anchor for name in self.actor_ids],dtype=bool)[:,None]
        continuing=np.logical_and.accumulate(gaps<=0.,axis=1)[:,1:]
        observed=observed & ~(uncertain & continuing)
        remaining=gaps[:,1:]
        steps=int(((remaining<=0.) & observed).any(axis=0).sum())
        # Clearance must use a common set across alternatives. Do not rank
        # one candidate higher merely because it never exits an unresolved
        # anchor overlap and consequently supplies no measured clearance.
        observed_gaps=remaining[observed & ~uncertain]
        return steps,-float(observed_gaps.min()) if len(observed_gaps) else 0.

    def actors_for_token_budget(self, budget: int) -> tuple[str, ...]:
        if budget<1:
            raise ValueError('The bridge must reserve space for at least one actor')
        gaps = self.gaps[:,:,1:].min(axis=(0,2))
        order = sorted(zip(gaps,self.actor_ids,strict=True),key=lambda item:(max(0.,item[0]),item[0],item[1]))
        return tuple(name for _,name in order[:budget])

    def _first(self, marked, before, alternative):
        slots = np.argwhere(marked.T)
        if not len(slots):
            return None
        step, actor = slots[0]
        return ContactWitness(self.actor_ids[actor],self.times_s[step+1],float(before[actor,step]),float(alternative[actor,step]))


def _dense_times(trajectory):
    return np.arange(trajectory.num_poses * _SCORE_SUBSTEPS + 1) * (trajectory.interval_s / _SCORE_SUBSTEPS)


def _paths(plan, diagnostics):
    if diagnostics is None:
        return np.r_[0.,plan.candidates[0].trajectory.times_s], [
            np.vstack((np.zeros((1,3)), c.trajectory.poses)) for c in plan.candidates]
    times = _dense_times(plan.candidates[0].trajectory)
    by_id = {d.candidate_id:d.dense_poses for d in diagnostics}
    if len(by_id) != len(diagnostics):
        raise ValueError('Duplicate dense candidate identity')
    paths = []
    for c in plan.candidates:
        points = np.asarray(by_id.get(c.candidate_id, ()), dtype=np.float64)
        if (points.shape != (len(times),3) or not np.isfinite(points).all() or np.any(points[0])
                or not np.allclose(points[_SCORE_SUBSTEPS::_SCORE_SUBSTEPS], c.trajectory.poses,
                                   rtol=0., atol=1e-10)):
            raise ValueError('Dense samples must describe this exact Fast trajectory')
        paths.append(points)
    return times, paths


def measure_timed_contacts(plan: CandidateSet, actors, *, diagnostics=None) -> TimedContacts:
    """Use stored waypoints or Fast's exact dense poses, including jerk and curvature."""
    measured = _ordered_objects(actors)
    if len(measured)>1024 or len(plan.candidates)>8 or plan.candidates[0].trajectory.num_poses>12:
        raise ValueError('Unbounded timed footprint comparison')
    times, paths = _paths(plan, diagnostics)
    blocks = np.empty((len(plan.candidates),len(measured),len(times)),dtype='<f8')
    if measured:
        centers = np.array([actor.center_xyz[:2] for actor in measured])[:,None,:]
        pos = centers + np.array([actor.velocity_xy for actor in measured])[:,None,:]*times[None,:,None]
        facing = _rotation(np.array([actor.yaw for actor in measured]))
        dimensions = np.array([[actor.size_wlh[1]/2,actor.size_wlh[0]/2] for actor in measured])
        for i,poses in enumerate(paths):
            blocks[i] = _separating_gap(pos,facing,dimensions,poses)
        blocks[np.abs(blocks)<=_TOUCH_TOL_M] = 0.
        if not np.isfinite(blocks).all():
            raise ValueError('Timed footprint geometry must be finite')
    return TimedContacts(plan.snapshot_id, plan.candidates_hash, plan.t_ref_s, tuple(c.candidate_id for c in plan.candidates),
                          tuple(actor.object_id for actor in measured), actor_fingerprint(measured),
                          tuple(float(t) for t in times), blocks.tobytes())


def actor_fingerprint(actors):
    body = json.dumps([asdict(actor) for actor in _ordered_objects(actors)], sort_keys=True,
                      separators=(',',':'), allow_nan=False).encode()
    return sha256(body).hexdigest()


def _rotation(yaw):
    c,s = np.cos(yaw),np.sin(yaw)
    return np.stack((np.stack((c,s),axis=-1),np.stack((-s,c),axis=-1)),axis=-2)


def _separating_gap(positions, actor_axes, actor_extent, poses):
    ego_axes = _rotation(poses[:,2])
    ego_extent = np.array([(_EGO_FRONT_M+_EGO_REAR_M)/2,_EGO_WIDTH_M/2])
    ego_center = poses[:,:2]+(_EGO_FRONT_M-_EGO_REAR_M)/2*ego_axes[:,0]
    n,t = positions.shape[:2]
    axes = np.concatenate((np.broadcast_to(ego_axes[None],(n,t,2,2)),
                           np.broadcast_to(actor_axes[:,None],(n,t,2,2))),axis=2)
    distance = np.abs(np.einsum('ntkd,ntd->ntk',axes,positions-ego_center[None]))
    ego_support = np.abs(np.einsum('ntkd,tjd->ntkj',axes,ego_axes)) @ ego_extent
    actor_support = np.einsum('ntkj,nj->ntk',np.abs(np.einsum('ntkd,njd->ntkj',axes,actor_axes)),actor_extent)
    return (distance-ego_support-actor_support).max(axis=-1)
