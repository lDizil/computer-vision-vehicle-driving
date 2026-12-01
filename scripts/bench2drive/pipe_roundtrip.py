"""One real local pipe roundtrip with synthetic RGB/nav and a scripted candidate."""

from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

from carla_wire import (
    BODY_BYTES, CAMERA_NAMES, HEIGHT, WIDTH, FrameStamp, NavFix, RawObservation,
    read_observation, read_reply, resolve_reply, write_observation, write_reply,
)


def _worker():
    from carla_adapter import BoundDecision, SensorHistory, translate_control
    from hybrid_drive.contracts.planning import Candidate, CandidateSet
    from hybrid_drive.contracts.trajectory import Pose2D, Trajectory
    from hybrid_drive.safety.arbiter import SafetyArbiter
    from hybrid_drive.safety.fallback import BrakingConfig
    from hybrid_drive.safety.kinematics import KinematicLimits

    packet = read_observation(sys.stdin.buffer)
    capture = SensorHistory(session=packet.stamp.session, rear_axle_in_actor_ue_m=(-1.4, 0., 0.),
                            pinhole_verified=True).accept(packet).current
    limits = KinematicLimits(.5, 20., 8., 20.)
    motion = capture.low.motion
    scripted = [(motion.vx_mps * t + .5*t*t, 0., 0.) for t in (.5, 1., 1.5, 2., 2.5)]
    plan = CandidateSet("scripted", capture.low.snapshot_id, capture.low.ref_time_us / 1e6,
                        Pose2D(0., 0., 0.), (Candidate("ease_forward", Trajectory(scripted, .5)),))
    opened = monotonic()
    decision = SafetyArbiter(limits, BrakingConfig(4., 4.)).decide(
        plan, motion, now_monotonic_s=monotonic(), now_sim_s=plan.t_ref_s)
    reply = translate_control(capture, plan, BoundDecision.for_frame(capture, decision),
                              opened_s=opened, now_s=monotonic(), deadline_s=opened+1., limits=limits)
    write_reply(sys.stdout.buffer, reply)
    sys.stdout.buffer.flush()


def _parent():
    stamp = FrameStamp("offline-pipe-test", 1003, 500_000)
    nav = NavFix(stamp, (0.,)*6, (6., 0., 0., 0.))
    pixels = tuple(bytes([23 + i, 45, 180, 255]) * (WIDTH * HEIGHT) for i in range(len(CAMERA_NAMES)))
    packet = RawObservation(nav, pixels)
    request = BytesIO()
    write_observation(request, packet)
    started = monotonic()
    completed = subprocess.run([sys.executable, "-Bs", str(Path(__file__).resolve()), "--worker"],
                               input=request.getvalue(), capture_output=True, check=True, timeout=15.)
    wall = monotonic()-started
    reply = resolve_reply(stamp, packet.sha256, read_reply(BytesIO(completed.stdout)),
                          received_s=wall, deadline_s=15.)
    if reply.status != "candidate" or reply.control != (0., .5, 0.):
        raise RuntimeError("Unexpected local bridge output")
    print(json.dumps({
        "scope": "real two local pipes; synthetic inputs and scripted candidate; no models or CARLA",
        "local_python": sys.version.split()[0], "camera_body_bytes": BODY_BYTES, "wire_request_bytes": request.tell(),
        "session": reply.stamp.session, "frame": reply.stamp.frame, "sim_us": reply.stamp.sim_us,
        "binding_verified": reply.source_sha256 == packet.sha256, "status": reply.status,
        "sim_control_steer_throttle_brake": reply.control, "roundtrip_wall_s": wall,
    }, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        _worker()
    else:
        _parent()
