"""Synthetic transport/axes check; this neither launches CARLA nor evaluates driving."""

from io import BytesIO
import json
from math import atan2, cos, pi, sin
from pathlib import Path
import sys

import numpy as np

from carla_adapter import SensorHistory
from carla_navfix import PlanarNavFixProducer
from carla_wire import CAMERA_NAMES, CAMERA_SHAPE, pack_sensors, read_observation, write_observation
from test_carla_navfix import AXLE, FRAME, TIME, geo, packet


def main():
    session = 'navfix.synthetic'
    producer = PlanarNavFixProducer(session=session, rear_axle_in_actor_ue_m=AXLE, planar_verified=True)
    history = SensorHistory(session=session, rear_axle_in_actor_ue_m=AXLE, pinhole_verified=True)
    speed, rate = 5., .21  # Right-hand turn in UE; deliberately not a controller test.
    emitted = []
    for i in range(12):
        dt = i * .05
        x = speed / rate * sin(rate * dt)
        y = speed / rate * (1. - cos(rate * dt))
        data = packet(i, speed=speed, heading=pi/2. + rate*dt, position=geo(x, y))
        # Match the official callback and NumPy scalar classes; unit tests use array('d').
        values = {key: (np.int64(frame), np.asarray(value, dtype=np.float64)
                  if not isinstance(value, dict) else {'speed': np.float64(value['speed'])})
                  for key, (frame, value) in data.items()}
        current = producer.update(values, frame=np.int64(FRAME+i), game_time_s=np.float64(TIME+dt))
        if i == 0:
            assert current.reason == 'warming_up' and current.fix is None
            continue
        assert current.reason == 'ready' and current.fix is not None
        if i not in (1, 11):
            continue
        images = {tag: (np.int64(FRAME+i), np.full(CAMERA_SHAPE, j + i, dtype=np.uint8))
                  for j, tag in enumerate(CAMERA_NAMES)}
        wire = pack_sensors(images, session=session, frame=FRAME+i, game_time_s=TIME+dt, navigation=current.fix)
        f = BytesIO()
        write_observation(f, wire)
        size = f.tell()
        f.seek(0)
        decoded = read_observation(f)
        observations = history.accept(decoded)
        assert observations.current.stamp == current.stamp and decoded.navigation == current.fix
        actual = observations.current.low
        np.testing.assert_allclose(actual.ego_to_world[:2, 3], (x, -y), atol=1e-4, rtol=0.)
        assert abs(atan2(actual.ego_to_world[1, 0], actual.ego_to_world[0, 0]) + rate*dt) < 1e-10
        np.testing.assert_allclose((actual.motion.vx_mps, actual.motion.ay_mps2), (speed, -speed*rate), atol=1e-10)
        if i == 11:
            prior = observations.previous
            assert prior is not None and prior.stamp.frame == FRAME+1
            assert actual.ref_time_us - prior.low.ref_time_us == 500_000
            assert prior.low.content_sha256 != actual.content_sha256
        else:
            assert observations.previous is None
        emitted.append({'frame': FRAME+i, 'time_us': actual.ref_time_us, 'wire_bytes': size,
                        'pose_m': actual.ego_to_world[:3, 3].tolist(),
                        'model_ay_mps2': actual.motion.ay_mps2,
                        'prior_frame': None if observations.previous is None else observations.previous.stamp.frame})
    report = {'kind': 'synthetic-python-sensor-wire-integration', 'carla_started': False,
              'python': sys.version.split()[0], 'numpy': np.__version__, 'reported_frames': emitted}
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
