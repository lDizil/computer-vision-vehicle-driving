"""Local monotonic timings for real-sized packets and mock workers, not CARLA."""

import json
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import carla_wire as wire
from carla_frame_supervisor import FrameSupervisor


ROOT = Path(__file__).parent


def request(frame):
    stamp = wire.FrameStamp('supervisor.stand', frame, frame*50_000)
    nav = wire.NavFix(stamp, (0.,0.,0.,0.,0.,0.), (5.,0.,0.,0.))
    return wire.RawObservation(nav, (bytes(wire.CAMERA_BYTES),)*len(wire.CAMERA_NAMES))


def run_worker(mode, *args):
    return FrameSupervisor([sys.executable,'-B','-u',str(ROOT/'mock_frame_worker.py'),mode,'full',*args])


def measure(worker, observation, budget):
    before = monotonic()
    reply = worker.exchange(observation,deadline_s=before+budget)
    elapsed = monotonic()-before
    assert reply.stamp == observation.stamp and reply.source_sha256 == observation.sha256
    return {'frame':reply.stamp.frame, 'status':reply.status, 'budget_s':budget, 'exchange_s':elapsed,
            'retired_reason':worker.retired_reason, 'control':reply.control}


def main():
    first, second = request(150), request(151)
    with run_worker('ok') as supervisor:
        echoes = [measure(supervisor,observed,.5) for observed in (first,second)]
    assert all(r['status']=='candidate' for r in echoes)
    with TemporaryDirectory(prefix='proof-ready-',dir=ROOT) as folder:
        marker = Path(folder)/'ready'
        with run_worker('blocked_stdin',str(marker)) as supervisor:
            limit = monotonic()+1.5
            while not marker.is_file() and monotonic()<limit:
                sleep(.005)
            assert marker.is_file(), 'Fixture worker did not report readiness'
            blocked = measure(supervisor,first,.12)
            after = measure(supervisor,second,.12)
            assert blocked['retired_reason']=='request_deadline' and blocked['status']=='deadline_expired'
            assert after['status']=='no_decision'
            assert supervisor.returncode is None
            began = monotonic()
            exit_code = supervisor.close(terminate_grace_s=.025,reap_timeout_s=.5)
            cleanup = {'elapsed_s':monotonic()-began,'returncode':exit_code,'outside_frame_deadline':True}
    with run_worker('partial') as supervisor:
        partial = measure(supervisor,first,.25)
    assert partial['retired_reason']=='reply_deadline' and partial['status']=='deadline_expired'
    with run_worker('premature_valid') as supervisor:
        premature = measure(supervisor,first,.8)
    assert premature['status']=='no_decision' and premature['retired_reason']=='early_stdout'
    result = {'kind':'local_opaque_stdio_mock_not_carla', 'python':sys.version.split()[0], 'os':platform.system(),
              'body_bytes':sum(len(v) for v in first.bgra), 'bgra_views':len(first.bgra), 'echoes':echoes,
              'blocked_stdin':blocked,'next_frame_after_timeout':after,'cleanup':cleanup,
              'partial_reply':partial,'premature_valid_header_based_reply':premature}
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
