"""Early what-if query about a visible obstruction, without inventing a detected actor."""

from dataclasses import replace

import numpy as np
import torch

from hybrid_drive.contracts._validation import finite_real
from hybrid_drive.experiments.camera_reobservation import bind_tracking_seed, localized_region
from hybrid_drive.experiments.forward_advisory import OcclusionForecast, SurfaceOcclusionForecast, world_track
from hybrid_drive.experiments.forward_risk import ForecastComputation, hypothetical_extension
from hybrid_drive.experiments.hybrid_replay import _LIMITS
from hybrid_drive.experiments.live_hybrid import _same_capture
from hybrid_drive.experiments.occlusion_action import future_stop_distances
from hybrid_drive.experiments.occlusion_geometry import consistent_rear, inspect_shadow, rebase_static
from hybrid_drive.experiments.stereo_screen import (
    MeasuredScreen, comparable_screen_shape, observe_screens, shadow_line_from_surface,
)
from hybrid_drive.experiments.stop_resume import same_wire_rgb
from hybrid_drive.safety.kinematics import check_kinematics


class OcclusionRiskEstimator:
    def __init__(self, model, *, measured_surface=False):
        self._model = model
        self._measured_surface = measured_surface

    @torch.no_grad()
    def inspect(self, prepared, previous_high, current_high):
        _same_capture(prepared.previous, previous_high)
        _same_capture(prepared.current, current_high)
        if not (same_wire_rgb(prepared.previous, previous_high) and same_wire_rgb(prepared.current, current_high)):
            return ForecastComputation('unbound_shadow_pixels')
        feature_maps = prepared.features.feature_maps
        if feature_maps._version != prepared.feature_version:
            raise ValueError('Shadow query must use the immutable prepared Fast features')
        eligible = tuple(c for c in prepared.plan.candidates
                         if check_kinematics(c.trajectory, prepared.motion, _LIMITS).within_limits)
        if len(eligible) < 2:
            return ForecastComputation('fewer_than_two_hypotheses')
        try:
            extended = tuple(hypothetical_extension(c) for c in eligible)
        except ValueError:
            return ForecastComputation('shadow_query_outside_plan_grid')
        distances = tuple(future_stop_distances(c) for c in extended)
        if distances[0] is None or all(d is None for d in distances[1:]):
            return ForecastComputation('shadow_query_outside_straight_envelope')
        hypotheses, diagnostics = self._grounded_hypotheses(previous_high,current_high)
        if not hypotheses:
            return ForecastComputation(diagnostics)
        comparisons = 0
        scored = False
        for actor, line, witness in hypotheses:
            triggered = np.flatnonzero(distances[0] > line)
            if not len(triggered) or float(extended[0].trajectory.times_s[triggered[0]]) < 2.5:
                continue
            alternatives = tuple(i for i, d in enumerate(distances[1:], 1) if d is not None and not np.any(d > line))
            if not alternatives:
                continue
            comparisons += len(alternatives)
            seed = localized_region(actor, current_high)
            if seed is None:
                continue
            plan = replace(prepared.plan, plan_id=prepared.plan.plan_id + '-shadow-hypothesis', candidates=extended)
            # Feed the observed foreground screen and the geometric what-if
            # paths to the existing Bridge. No hypothetical pedestrian box
            # appears in the pixels, in Fast, or in this actor list.
            scene = replace(prepared.forecast.scene, plan=plan, boxes=(actor,))
            if actor.object_id not in self._model._actor_regions(prepared.features, scene, prepared.current):
                continue
            ids = (eligible[0].candidate_id, *(eligible[i].candidate_id for i in alternatives))
            risks = self._model._scores(prepared.features, scene, ids)
            scored = True
            if feature_maps._version != prepared.feature_version:
                raise ValueError('Shadow reader mutated prepared features')
            try:
                if not isinstance(risks, dict) or set(risks) != set(ids):
                    raise ValueError('Expected exactly the queried candidates')
                risks = {key: finite_real(value, 'shadow risk score') for key, value in risks.items()}
            except ValueError:
                return ForecastComputation('invalid_shadow_readout', None, comparisons, True)
            if not any(risks[key] < risks[ids[0]] for key in ids[1:]):
                continue
            ref = prepared.plan.t_ref_s
            first_t = float(extended[0].trajectory.times_s[triggered[0]])
            seed = bind_tracking_seed(seed, current_high, prepared.current)
            args=(ref,prepared.current.content_sha256,current_high.content_sha256,prepared.plan.candidates_hash,
                  current_high.rig_id,seed,ref+first_t,ref+6.,
                  world_track(replace(actor,velocity_xy=(0.,0.)),current_high))
            event=(SurfaceOcclusionForecast(*args,witness,witness.center_in_world(current_high))
                   if isinstance(witness,MeasuredScreen) else OcclusionForecast(*args,witness))
            return ForecastComputation('issued', event, comparisons, True)
        status = 'shadow_did_not_confirm_alternative' if scored else 'shadow_no_grounded_path_difference'
        return ForecastComputation(status,None,comparisons,scored)

    def _grounded_hypotheses(self, previous, current):
        if self._measured_surface:
            # Comparing in world coordinates uses two actual causal observations;
            # a single textured patch alone is not evidence of persistence.
            if not 350_000 <= current.ref_time_us-previous.ref_time_us <= 650_000:
                return (), 'shadow_unsupported_pair_interval'
            screens=observe_screens(current)
            if not screens:
                return (), 'no_independent_stereo_screen'
            before=tuple((v.center_in_world(previous),v) for v in observe_screens(previous))
            results=[]
            for j,screen in enumerate(screens):
                now=np.asarray(screen.center_in_world(current))
                same=[v for x,v in before if np.all(np.abs(now-x)<=(.40,.42,.42))]
                if len(same)!=1 or not comparable_screen_shape(screen,same[0]):
                    continue
                line=shadow_line_from_surface(current,screen)
                if line is not None:
                    results.append((screen.as_bridge_prior(j),line,screen))
            return tuple(results),'no_persistent_supported_stereo_shadow'

        actors, diagnostics=self._proposals(previous,current)
        if not actors:
            return (), diagnostics
        selected=sorted(actors,key=lambda a:(-a.confidence,abs(a.center_xyz[1]),a.object_id))
        result=[]
        for actor in selected:
            now=inspect_shadow(current,actor).evidence
            if now is None:
                continue
            prior=inspect_shadow(previous,rebase_static(actor,current,previous)).evidence
            if prior is not None and consistent_rear(prior.surfaces,now.surfaces):
                result.append((actor,now.guard_line_x_m,now.surfaces))
        return tuple(result),'shadow_no_verified_current_surface'

    def _proposals(self, previous, current):
        observer = self._model.observer
        if getattr(observer, 'provides_screen_proposals', False) is True:
            candidates, receipt = observer.observe_screen_proposals(current)
            if receipt != current.content_sha256:
                raise ValueError('Screen proposals were not observed on this capture')
            return candidates, 'shadow_no_independent_screen_proposals'
        actors, audit = observer.observe(previous, current)
        if audit.get('status') != 'pair_observed':
            return (), 'shadow_no_independent_pair'
        return actors, 'shadow_no_independent_screen_proposals'
