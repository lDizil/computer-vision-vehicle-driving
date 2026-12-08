"""Relay the existing sensor wire and model diagnostics, without interpreting packets."""

from pathlib import Path
import os
import socket
import sys
from threading import Thread


BRIDGE = Path('/bridge')
SIZE = 128 * 1024


def stdin_to_model(wire):
    try:
        while data := os.read(0, SIZE):
            wire.sendall(data)
    except OSError:
        pass
    finally:
        try:
            wire.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def model_output(channel, fd):
    try:
        while data := channel.recv(SIZE):
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
    except OSError:
        pass


def relay(bridge=BRIDGE):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as wire, \
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as diagnostic:
        wire.connect(str(bridge / 'frames.sock'))
        diagnostic.connect(str(bridge / 'diagnostics.sock'))
        incoming = Thread(target=stdin_to_model, args=(wire,), daemon=True)
        notices = Thread(target=model_output, args=(diagnostic, 2), daemon=True)
        incoming.start()
        notices.start()
        model_output(wire, 1)
        notices.join(timeout=3)


if __name__ == '__main__':
    try:
        relay()
    except OSError as error:
        sys.exit(f'Webots model wire: {error}')
