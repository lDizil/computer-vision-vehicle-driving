from dataclasses import replace
from math import cos, radians, sin
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hybrid_drive.contracts.motion import EgoMotion
from hybrid_drive.contracts.planning import Candidate, CandidateSet
from hybrid_drive.contracts.sensors import CameraSnapshot, SURROUND_ORDER, SurroundView
from hybrid_drive.contracts.trajectory import Pose2D, Trajectory
from hybrid_drive.experiments.forward_advisory import PublishedForecast, review_forecast
from hybrid_drive.experiments.forward_risk import ForwardRiskEstimator
from hybrid_drive.experiments.hybrid_replay import _BRAKING, _LIMITS
from hybrid_drive.experiments.live_forward_session import LiveForwardSession
from hybrid_drive.experiments.object_time_hybrid import PreparedObjectTime
from hybrid_drive.fast.forecast_proposals import ForecastObject
from hybrid_drive.fast.scene_payload import FastScene, RoadEvidence, SceneGrid
from hybrid_drive.geometry.camera import CameraCalibration
from hybrid_drive.safety.arbiter import SafetyArbiter


EPOCH = "crossing"
FORWARD_CAMERA = np.array(((0., -1., 0., 0.), (0., 0., -1., 1.5),
                           (1., 0., 0., 0.), (0., 0., 0., 1.)))
ROAD = RoadEvidence(SceneGrid(-4., -12., 1., 40, 24), np.full((40, 24), .9),
                    np.zeros((40, 24)), np.ones((40, 24), dtype=bool))
YY, XX = np.indices((216, 384))


def shot(t, x, speed=4., *, blank=False):
    stamp = round((10. + t) * 1e6)
    pose = np.eye(4)
    pose[0, 3] = x
    rgb = np.stack(((7 * XX + 11 * YY + stamp // 100_000) % 192 + 32,
                    (8 * YY + 3 * XX) % 192 + 32, (XX + YY) % 192 + 32), axis=-1).astype(np.uint8)
    if blank:
        rgb[:] = 0
    views = []
    for direction, azimuth in zip(SURROUND_ORDER, (0, 55, -55, 125, -125, 180), strict=True):
        a = radians(azimuth)
        rel = np.array(((cos(a), sin(a), 0., 0.), (-sin(a), cos(a), 0., 0.),
                        (0., 0., 1., 0.), (0., 0., 0., 1.)))
        cal = CameraCalibration(direction.value, 384, 216,
                                ((272., 0., 192.), (0., 272., 108.), (0., 0., 1.)), FORWARD_CAMERA @ rel)
        views.append(SurroundView(direction, cal, rgb, capture_us=stamp))
    return CameraSnapshot(f"shot-{stamp}", stamp, pose, EgoMotion(speed, 0., 0., 0.),
                          views, rig_id="test-rig", max_skew_us=0)


def crossing_actor(view, name):
    t = view.ref_time_us / 1e6 - 10.
    return ForecastObject(name, (23. - view.ego_to_world[0, 3], -4. + .9 * t, .85),
                          (.6, .6, 1.7), 0., (0., .9), .9)


def trajectory(speed, deceleration):
    times = np.arange(.5, 2.51, .5)
    if deceleration:
        times = np.minimum(times, speed / deceleration)
    return Trajectory(np.column_stack((speed * times - .5 * deceleration * times**2, times * 0, times * 0)), .5)


class ScriptedModel:
    """Replace only the learned detections and logits; use the actual planner handoff and arbiter."""

    def __init__(self):
        self.observer = self
        self.seen = Event()
        self.release = Event()
        self.release.set()
        self.nominate = True
        self.actor_token = True
        self.slow_plan = None
        self.fast_calls = []

    def prepare_fast(self, previous, current):
        self.fast_calls.append(current.ref_time_us)
        speed = current.motion.vx_mps
        stamp = current.ref_time_us / 1e6
        plan = CandidateSet(f"plan-{current.snapshot_id}", current.snapshot_id, stamp,
                            Pose2D(current.ego_to_world[0, 3], 0., 0.),
                            (Candidate("maintain", trajectory(speed, 0.)), Candidate("brake", trajectory(speed, 3.))))
        actor = crossing_actor(current, "current-track")
        scene = FastScene(current.snapshot_id, current.content_sha256, current.ref_time_us, (actor,), plan, ROAD)
        reports = {c.candidate_id: SimpleNamespace(offroad_samples=0, unknown_samples=0, first_offroad_s=None) for c in plan.candidates}
        features = SimpleNamespace(feature_maps=torch.zeros(1))
        output = SimpleNamespace(scene=scene, paired_road=SimpleNamespace(comparisons=(), assessments=reports))
        return PreparedObjectTime(previous, current, features, features.feature_maps._version, output, plan, current.motion)

    def observe(self, _previous, current):
        self.seen.set()
        if not self.release.wait(3.):
            raise TimeoutError("test observer was not released")
        return (crossing_actor(current, "independent-track"),), {}

    def _actor_regions(self, _features, scene, _current):
        return {actor.object_id for actor in scene.boxes} if self.actor_token else set()

    def _scores(self, _features, scene, order):
        self.slow_plan = scene.plan
        return {key: float(self.nominate and key == "maintain") for key in order}


@pytest.fixture
def warning():
    model = ScriptedModel()
    past, source = shot(-.5, -2.), shot(0., 0.)
    ready = model.prepare_fast(past, source)
    computed = ForwardRiskEstimator(model).inspect(ready, past, source)
    assert computed.disposition == "issued" and computed.language_scored
    assert (computed.event.risk_start_s, computed.event.risk_end_s) == (14.75, 15.75)
    return model, ready, PublishedForecast(computed.event, EPOCH, 0., 3.2)


def fresh(model, t=3.5, *, blank=False):
    return model.prepare_fast(shot(t - .5, 4. * (t - .5)), shot(t, 4. * t, blank=blank))


def check(ready, publication, *, clock=lambda: 3.5, epoch=EPOCH):
    return review_forecast(ready, publication, epoch_id=epoch, clock=clock)


def with_boxes(ready, boxes):
    scene = replace(ready.forecast.scene, boxes=boxes)
    return replace(ready, forecast=SimpleNamespace(scene=scene, paired_road=ready.forecast.paired_road))


def test_distant_what_if_must_use_real_actor_token_and_risk_readout():
    model = ScriptedModel()
    past, source = shot(-.5, -2.), shot(0., 0.)
    ready = model.prepare_fast(past, source)
    advisor = ForwardRiskEstimator(model)
    model.actor_token = False
    assert advisor.inspect(ready, past, source).disposition == "actor_not_in_bridge"
    assert model.slow_plan is None
    model.actor_token, model.nominate = True, False
    assert advisor.inspect(ready, past, source).disposition == "slow_did_not_confirm_alternative"
    assert model.slow_plan.candidates[0].trajectory.times_s[-1] == 5.5
    assert ready.plan.candidates[0].trajectory.times_s[-1] == 2.5


def test_new_nomination_is_bound_to_fresh_plan(warning):
    model, source, pub = warning
    ready = fresh(model)
    verdict = check(ready, pub)
    assert verdict.disposition == "applied_fresh_forecast"
    assert verdict.remaining_lead_s == pytest.approx(1.25)
    assert verdict.matched_actor_id == "current-track"
    action = verdict.arbitration
    assert action.selection.candidate_id == "brake"
    assert action.trajectory.num_poses == ready.plan.candidates[0].trajectory.num_poses == 5
    assert action.slow.applied_result.candidates_hash == ready.plan.candidates_hash != source.plan.candidates_hash
    assert action.slow.request.valid_until_sim_s == ready.plan.t_ref_s
    assert not hasattr(pub.event, "vetoed_candidate_ids")


@pytest.mark.parametrize(("fault", "expected"), [
    ("epoch", "wrong_capture_epoch"),
    ("blank", "no_current_actor_pixels"),
    ("missing", "current_track_missing_or_ambiguous"),
    ("ambiguous", "current_track_missing_or_ambiguous"),
    ("diverges", "forecast_risk_not_confirmed_on_current_plan"),
    ("horizon", "risk_window_outside_fresh_horizon"),
    ("wall", "expired_wall_age"),
    ("during_check", "expired_wall_age"),
    ("during_arbiter", "expired_during_arbitration"),
    ("late", "risk_window_too_late"),
    ("common_contact", "no_supported_fresh_change"),
    ("road_contact", "no_supported_fresh_change"),
])
def test_unconfirmed_forecast_never_has_authority(warning, fault, expected):
    model, _, pub = warning
    ready = fresh(model, 4.5 if fault == "late" else 3.0 if fault == "horizon" else 3.5,
                  blank=fault == "blank")
    actor, = ready.forecast.scene.boxes
    if fault == "missing":
        ready = with_boxes(ready, ())
    if fault == "ambiguous":
        ready = with_boxes(ready, (actor, replace(actor, object_id="next-to-it")))
    if fault == "diverges":
        ready = with_boxes(ready, (replace(actor, velocity_xy=(.85, .9)),))
    if fault == "common_contact":
        truck = ForecastObject("truck", (9., 0., 1.), (1., 10., 2.), 0., (0., 0.), .9)
        ready = with_boxes(ready, (actor, truck))
    if fault == "road_contact":
        ready.forecast.paired_road.assessments["brake"] = SimpleNamespace(offroad_samples=1, first_offroad_s=1.)
    clocks = {"wall": (6.,), "during_check": (5.99, 6.01), "during_arbiter": (5.97, 5.99, 6.01)}
    read_clock = iter(clocks.get(fault, (3.5, 3.5, 3.5))).__next__
    verdict = check(ready, pub, clock=read_clock, epoch="replacement" if fault == "epoch" else EPOCH)
    assert verdict.disposition == expected
    assert verdict.arbitration.selection.candidate_id == "maintain"
    assert not verdict.arbitration.slow.used


def test_pending_work_cannot_delay_fast_or_survive_wrong_epoch():
    model = ScriptedModel()
    model.release.clear()
    now = [0.]
    session = LiveForwardSession(model, epoch_id=EPOCH, clock=lambda: now[0])

    def step(t, epoch=EPOCH):
        a, b = shot(t - .5, 4. * (t - .5)), shot(t, 4. * t)
        return session.advance(a, b, a, b, epoch_id=epoch)

    try:
        initial = step(0.)
        assert initial.arbitration.selection.candidate_id == "maintain"
        assert model.seen.wait(1.) and initial.worker_busy
        prior = session._flight.work
        now[0] = 3.0
        assert step(3.).arbitration.selection.candidate_id == "maintain"
        assert session._flight.work is prior and model.fast_calls == [10_000_000, 13_000_000]
        with pytest.raises(ValueError, match="mix capture epochs"):
            step(3.5, "another-recording")
        now[0] = 3.2
        model.release.set()
        assert prior.result(timeout=2.)[0].disposition == "issued"
        now[0] = 3.5
        after = step(3.5)
        assert after.last_worker_status == "revoked_capture" and after.advisory is None
        assert after.arbitration.selection.candidate_id == "maintain"
    finally:
        model.release.set()
        session.close()


def test_packet_binds_independent_pixels_even_with_same_capture_time(warning):
    model, source, pub = warning
    now = [0.]
    session = LiveForwardSession(model, epoch_id=EPOCH, clock=lambda: now[0])
    estimator = session._estimator.inspect

    def corrupt(*args):
        issued = estimator(*args)
        return replace(issued, event=replace(pub.event, independent_capture_sha256="a" * 64))

    session._estimator.inspect = corrupt
    try:
        session.advance(source.previous, source.current, source.previous, source.current, epoch_id=EPOCH)
        session._flight.work.result(timeout=2.)
        now[0] = 3.5
        target = fresh(model)
        output = session.advance(target.previous, target.current, target.previous, target.current, epoch_id=EPOCH)
        assert output.last_worker_status == "wrong_forecast_anchor"
        assert output.advisory is None and output.arbitration.selection.candidate_id == "maintain"
    finally:
        session.close()


def crossing_runtime(use_advice):
    """Update simulated pose from the selected trajectory; give the gate no collision labels."""
    model = ScriptedModel()
    now = [0.]
    session = LiveForwardSession(model, epoch_id=EPOCH, clock=lambda: now[0]) if use_advice else None
    arbiter = SafetyArbiter(_LIMITS, _BRAKING)
    model.release.clear()
    prior = shot(-.5, -2.)
    x, speed = 0., 4.
    trace = []
    try:
        for tick in range(13):
            t = tick * .5
            now[0] = t
            current = shot(t, x, speed)
            if session:
                if t == 3.5:
                    now[0] = 3.2
                    model.release.set()
                    assert session._flight.work.result(timeout=2.)[0].disposition == "issued"
                    now[0] = t
                live = session.advance(prior, current, prior, current, epoch_id=EPOCH)
                action = live.arbitration
                mode = live.advisory.disposition if live.advisory else "-"
            else:
                plan = model.prepare_fast(prior, current).plan
                action = arbiter.decide(plan, current.motion, now_monotonic_s=t, now_sim_s=plan.t_ref_s)
                mode = "-"
            y = -4. + .9 * t
            contact = x - 1. <= 23.3 and x + 3.5 >= 22.7 and abs(y) <= 1.25
            trace.append((t, round(x, 3), round(speed, 3), mode, action.selection.candidate_id, contact))
            prior = current
            distance = action.trajectory.poses[0, 0]
            x += distance
            speed = max(0., 4. * distance - speed)  # speed after the constant-acceleration half-step
    finally:
        model.release.set()
        if session:
            session.close()
    return trace


def test_delayed_forecast_changes_closed_loop_not_previous_frame():
    solo = crossing_runtime(False)
    hybrid = crossing_runtime(True)
    assert solo[:7] == hybrid[:7]
    assert hybrid[7][3:5] == ("applied_fresh_forecast", "brake")
    assert hybrid[8][1] < solo[8][1]
    assert [row[0] for row in solo if row[-1]] == [5., 5.5]
    assert not any(row[-1] for row in hybrid)


def textured_crossing_frame(t, *, occluded=False, stationary=False):
    """Render a moving textured silhouette; the sequence is synthetic, not a model score."""
    import cv2

    from hybrid_drive.experiments.camera_reobservation import _project

    snap = shot(t, 3.5 * t)
    center, velocity = ((23. - 3.5 * t, -1.85, .85), (0., 0.)) if stationary else (
        (23. - 3.8 * t, -4. + .9 * t, .85), (-.3, .9))
    actor = ForecastObject("live-pedestrian", center, (1.45, 1.15, 1.7), 0., velocity, .9)
    view = snap.views[0]
    h, w = view.calibration.height, view.calibration.width
    px = np.array(_project(actor, view.calibration)) * np.array([w, h, w, h]) - .5
    cols, rows = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    xm = (cols - px[0]) / (px[2] - px[0]) * 47.
    ym = (rows - px[1]) / (px[3] - px[1]) * 47.
    texture = np.random.default_rng(42).integers(50, 245, size=(8, 8), dtype=np.uint8)
    pattern = cv2.resize(texture, (48, 48), interpolation=cv2.INTER_CUBIC)
    gray = cv2.remap(pattern, xm.astype(np.float32), ym.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=42)
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    if occluded:
        rgb[:] = 42
    front = SurroundView(view.direction, view.calibration, rgb, capture_us=snap.ref_time_us)
    return CameraSnapshot(snap.snapshot_id, snap.ref_time_us, snap.ego_to_world, snap.motion,
                          (front, *snap.views[1:]), rig_id=snap.rig_id, max_skew_us=0), actor


@pytest.fixture
def visual_warning():
    from hybrid_drive.experiments.camera_reobservation import bind_tracking_seed, localized_region
    from hybrid_drive.experiments.forward_advisory import ForecastEvent, world_track

    frames, actors = zip(*(textured_crossing_frame(i * .5) for i in range(8)), strict=True)
    source = frames[0]
    stale_velocity = replace(actors[0], velocity_xy=(0., .9))
    pin = localized_region(stale_velocity, source)
    assert pin is not None
    prepared = ScriptedModel().prepare_fast(frames[-2], frames[-1])
    ready = with_boxes(prepared, (actors[-1],))
    event = ForecastEvent(source.ref_time_us / 1e6, source.content_sha256, source.content_sha256, "a" * 64,
                          source.rig_id, bind_tracking_seed(pin, source, source), 14.75, 15.75, world_track(stale_velocity,source))
    return ready, PublishedForecast(event, EPOCH, 0., 3.2), frames, actors[-1]


def test_visual_track_repairs_old_motion_binding_not_the_latest_plan(visual_warning):
    ready, pub, history, _ = visual_warning
    baseline = check(ready, pub)
    assert baseline.disposition == "current_track_missing_or_ambiguous"
    result = review_forecast(ready, pub, epoch_id=EPOCH, clock=lambda: 3.5, camera_history=history)
    assert result.camera.status == "confirmed", result.camera
    assert result.camera.steps == 7
    assert result.disposition == "applied_fresh_forecast"
    assert result.arbitration.selection.candidate_id == "brake"
    assert result.arbitration.slow.applied_result.candidates_hash == ready.plan.candidates_hash


@pytest.mark.parametrize(("fault", "expected"), [
    ("gap", "missing_or_foreign_exposure"),
    ("foreign", "missing_source_or_history"),
    ("occlusion", "flow_lost"),
    ("neighbor", "competing_current_boxes"),
    ("speed", "no_consistent_fresh_box"),
    ("no_box", "no_consistent_fresh_box"),
    ("unknown_road", "confirmed"),
    ("unbound", "source_pixels_unbound"),
    ("repeat", "repeated_or_incompatible_exposure"),
    ("repeat_clock", "repeated_or_incompatible_exposure"),
    ("offset_clock", "repeated_or_incompatible_exposure"),
    ("frozen_patch", "no_local_image_motion"),
])
def test_camera_history_is_not_an_authority_on_its_own(visual_warning, fault, expected):
    ready, pub, history, actor = visual_warning
    if fault == "gap":
        history = (*history[:3], *history[4:])
    elif fault == "foreign":
        history = history[1:]
    elif fault == "occlusion":
        history = (*history[:3], textured_crossing_frame(1.5, occluded=True)[0], *history[4:])
    elif fault == "unbound":
        pub = replace(pub,event=replace(pub.event,source_region=replace(pub.event.source_region,tracking_rgb_sha256=None)))
    elif fault in ("repeat", "repeat_clock"):
        base = history[3]
        views = base.views
        old = history[2].views[0]
        front = SurroundView(views[0].direction, views[0].calibration,
                             old.rgb if fault == "repeat" else views[0].rgb,
                             capture_us=old.capture_us if fault == "repeat_clock" else views[0].capture_us)
        replacement = CameraSnapshot(base.snapshot_id,base.ref_time_us,base.ego_to_world,base.motion,
                                     (front,*views[1:]),rig_id=base.rig_id,max_skew_us=500_000)
        history = (*history[:3],replacement,*history[4:])
    elif fault == "offset_clock":
        # The tuple references advance normally but the chosen camera itself
        # is two seconds old. Caller-supplied max_skew cannot authorize it.
        old_frames = []
        for f in history:
            v = f.views[0]
            front = SurroundView(v.direction,v.calibration,v.rgb,capture_us=f.ref_time_us-2_000_000)
            old_frames.append(CameraSnapshot(f.snapshot_id,f.ref_time_us,f.ego_to_world,f.motion,
                              (front,*f.views[1:]),rig_id=f.rig_id,max_skew_us=2_000_000))
        h0 = old_frames[0]
        pub = replace(pub,event=replace(pub.event,source_capture_sha256=h0.content_sha256))
        fresh_ready = ScriptedModel().prepare_fast(old_frames[-2],old_frames[-1])
        ready, history = with_boxes(fresh_ready,(actor,)), tuple(old_frames)
    elif fault == "frozen_patch":
        source_view = history[0].views[0]
        frozen = [history[0]]
        for k, f in enumerate(history[1:],1):
            rgb = source_view.rgb.copy()
            rgb[0,0] = k
            front = SurroundView(f.views[0].direction,f.views[0].calibration,rgb,capture_us=f.ref_time_us)
            frozen.append(CameraSnapshot(f.snapshot_id,f.ref_time_us,f.ego_to_world,f.motion,(front,*f.views[1:]),
                          rig_id=f.rig_id,max_skew_us=0))
        fresh_ready = ScriptedModel().prepare_fast(frozen[-2],frozen[-1])
        ready, history = with_boxes(fresh_ready,(actor,)), tuple(frozen)
    elif fault == "unknown_road":
        ready.forecast.paired_road.assessments["brake"].unknown_samples=1
    elif fault == "neighbor":
        ready = with_boxes(ready, (actor, replace(actor, object_id="similar-neighbor")))
    elif fault == "speed":
        ready = with_boxes(ready, (replace(actor, velocity_xy=(-40., .9)),))
    elif fault == "no_box":
        ready = with_boxes(ready, ())
    result = review_forecast(ready, pub, epoch_id=EPOCH, clock=lambda: 3.5, camera_history=history)
    assert result.camera.status == expected, result.camera
    assert result.arbitration.selection.candidate_id == "maintain" and not result.arbitration.slow.used



def test_camera_ego_motion_does_not_confirm_a_moving_object_from_static_pixels(visual_warning):
    from hybrid_drive.experiments.camera_reobservation import bind_tracking_seed, localized_region
    from hybrid_drive.experiments.forward_advisory import world_track

    _, pub, _, _ = visual_warning
    frames, actors = zip(*(textured_crossing_frame(i * .5, stationary=True) for i in range(8)), strict=True)
    source = frames[0]
    pin = bind_tracking_seed(localized_region(actors[0],source),source,source)
    guessed = replace(actors[0],velocity_xy=(0., .5))
    event = replace(pub.event,source_capture_sha256=source.content_sha256,source_region=pin,track=world_track(guessed,source))
    fresh = ScriptedModel().prepare_fast(frames[-2],frames[-1])
    ready = with_boxes(fresh,(replace(actors[-1],velocity_xy=(0., .4)),))
    result = review_forecast(ready,replace(pub,event=event),epoch_id=EPOCH,clock=lambda:3.5,camera_history=frames)
    assert result.camera.status == "stationary_projection_not_ruled_out", result.camera
    assert result.arbitration.selection.candidate_id == "maintain"


def test_nonfinite_long_horizon_preference_cannot_publish(warning):
    model, ready, _ = warning
    model._scores = lambda *_: {"maintain":1., "brake":float("nan")}
    result = ForwardRiskEstimator(model).inspect(ready, ready.previous, ready.current)
    assert result.disposition == "invalid_slow_readout" and result.event is None
