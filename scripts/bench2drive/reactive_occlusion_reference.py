"""Sensor-only controls for the local wire fixture, not perception models."""

import sys

import numpy as np

from carla_wire import CAMERA_SHAPE, ControlReply, read_observation, write_reply


_STOP = (0., 0., 1.)
_COAST = (0., 0., 0.)
_PROCEED = (0., 1., 0.)
_MODES = ("coast", "approach-yield-proceed", "stop")
_NO_MOTION_HOLD_US = 2_000_000


class ReferenceControl:
    def __init__(self, mode):
        if mode not in _MODES:
            raise ValueError("Unknown reference control")
        self._mode = mode
        self._first = True
        self._braking = False
        self._proceed = False
        self._seen_motion = False
        self._started_wait_us = None
        self._previous = None

    def reply(self, packet):
        if self._first:
            self._first = False
            return ControlReply(packet.stamp, packet.sha256, "no_decision", _STOP)
        if self._mode == "stop":
            return ControlReply(packet.stamp, packet.sha256, "no_decision", _STOP)
        control = _COAST if self._mode == "coast" else self._yield_control(packet)
        return ControlReply(packet.stamp, packet.sha256, "candidate", control)

    def _yield_control(self, packet):
        if self._proceed:
            return _PROCEED
        front = np.frombuffer(packet.bgra[0], dtype=np.uint8).reshape(CAMERA_SHAPE)
        if not self._braking:
            # Close raised foreground fills the upper image; ground paint does not.
            sky = front[0, CAMERA_SHAPE[1] // 2, :3]
            crop = front[6:int(CAMERA_SHAPE[0] * .28):4, 6:CAMERA_SHAPE[1] // 2:4, :3]
            self._braking = np.count_nonzero(np.any(crop != sky, axis=2)) >= 8
            return _STOP if self._braking else _COAST
        if packet.navigation.motion_ue[0] > 1e-8:
            return _STOP

        now_us = packet.stamp.sim_us
        pixels = front[::3, ::3, :3].copy()
        if self._previous is None:
            self._previous = pixels
            self._started_wait_us = now_us
            return _STOP
        # The camera is now stationary. No scene prior, actor IDs, or colors
        # are needed: yield until movement is confined beyond the central band.
        _, cols = np.nonzero(np.any(pixels != self._previous, axis=2))
        self._previous = pixels
        if cols.size >= 8:
            self._seen_motion = True
            if int(cols.min()) * 3 > CAMERA_SHAPE[1] * .59:
                self._proceed = True
        if not self._seen_motion and now_us - self._started_wait_us >= _NO_MOTION_HOLD_US:
            self._proceed = True
        return _PROCEED if self._proceed else _STOP


def main(mode):
    control = ReferenceControl(mode)
    while (packet := read_observation(sys.stdin.buffer)) is not None:
        write_reply(sys.stdout.buffer, control.reply(packet))
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main(*sys.argv[1:])
