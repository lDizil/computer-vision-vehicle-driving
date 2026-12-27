import io
import mmap

import pytest
import carla_wire as w
from acceleration.frame_ipc import SIZE, publish, receive


def test_round_trip_and_stale_slots():
    with mmap.mmap(-1, SIZE) as slot:

        def make(i):
            stamp = w.FrameStamp("test-ipc", i, 50000 * i)
            nav = w.NavFix(stamp, (0.0,) * 6, (0.0,) * 4)
            return w.RawObservation(
                nav,
                tuple(bytes([i + j]) * w.CAMERA_BYTES for j in range(6)),
                w.RouteIntent(4.0, 0.0, 20.0, 4.0),
            )

        def emit(packet):
            buf = io.BytesIO()
            publish(buf, packet, slot)
            return buf.getvalue()

        a, b = make(5), make(6)
        payload = emit(a)
        first = receive(io.BytesIO(payload), slot)
        assert first == a and first.bgra == a.bgra
        slot[10] ^= 1
        for data in (payload, payload[:-1], b"MVF1" + payload[4:]):
            with pytest.raises(ValueError):
                receive(io.BytesIO(data), slot)
        data = emit(b)
        assert receive(io.BytesIO(data), slot) == b
        assert first.bgra == a.bgra
        with pytest.raises(ValueError):
            receive(io.BytesIO(payload), slot)
