"""Tiny deterministic child for transport tests only (no model, CARLA or sockets)."""

from io import BytesIO
import json
import os
from pathlib import Path
import signal
from struct import pack, unpack
import sys
from time import sleep

import carla_wire as wire


def main(mode, fixture, ready=None):
    if fixture == 'tiny':
        wire.CAMERA_BYTES, wire.CAMERA_SHAPE = 24, (2, 3, 4)
    if mode == 'blocked_stdin':
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if ready is not None:
            Path(ready).touch()
        sleep(5.)
        return
    if mode == 'early_stdout':
        os.write(sys.stdout.fileno(), b'not a response to a complete request')
        sleep(4.)
        return
    if mode == 'premature_valid':
        magic, length = unpack('!4sI', sys.stdin.buffer.read(8))
        assert magic == b'MVF1'
        header = json.loads(sys.stdin.buffer.read(length))
        stamp = wire.FrameStamp(header['session'], header['frame'], header['us'])
        wire.write_reply(sys.stdout.buffer, wire.ControlReply(stamp, header['sha256'], 'candidate', (0.,.4,0.)))
        sleep(4.)  # A valid-looking reply for the right header, but no image body was consumed.
        return

    while True:
        packet = wire.read_observation(sys.stdin.buffer)
        if packet is None:
            return
        if mode == 'late':
            if ready is not None:
                Path(ready).touch()
            sleep(.8)
        if mode == 'oversized':
            sys.stdout.buffer.write(pack('!4sI', b'MVC1', 2**31))
            return
        stamp = packet.stamp
        if mode == 'wrong_frame':
            stamp = wire.FrameStamp(stamp.session, stamp.frame + 1, stamp.sim_us + 50_000)
        digest = '0'*64 if mode == 'wrong_digest' else packet.sha256
        control = (-.2 if mode == 'steer' else 0., .4, 0.)
        payload = BytesIO()
        wire.write_reply(payload, wire.ControlReply(stamp, digest, 'candidate', control, allow_steering=mode=='steer'))
        encoded = payload.getvalue()
        if mode in ('partial', 'truncated'):
            os.write(sys.stdout.fileno(), encoded[:11])
            if mode == 'truncated':
                return
            sleep(.8)
            os.write(sys.stdout.fileno(), encoded[11:])
            return
        if mode == 'surplus':
            os.write(sys.stdout.fileno(), encoded + encoded)
            return
        if mode == 'bad_digest':
            os.write(sys.stdout.fileno(), encoded.replace(b'0.4', b'0.5'))
            return
        if mode == 'split_ok':
            for i in range(0, len(encoded), 7):
                os.write(sys.stdout.fileno(), encoded[i:i+7])
            continue
        os.write(sys.stdout.fileno(), encoded)


if __name__ == '__main__':
    main(*sys.argv[1:])
