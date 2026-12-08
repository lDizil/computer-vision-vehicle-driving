"""One trusted local worker and one simulator frame in flight, POSIX stdio only."""

import os
import selectors
import stat
import subprocess
from math import isfinite
from numbers import Real
from threading import Lock
from time import monotonic

from carla_wire import (RawObservation, ReviewPoll, read_reply, resolve_reply, stop_reply,
                        write_observation, write_review_poll)


_MAX_WRITE = 64 * 1024
_MAX_REPLY_READ = 2048  # Matches the existing bounded reply body, not the camera payload.


class FrameSupervisor:
    """Local owner of a persistent binary stdin/stdout worker.

    Start and close outside frame deadlines. There are no retries or restarts
    here: after losing framing or freshness, retire the process permanently.
    A fresh instance is required for a different session or replacement worker.
    """

    def __init__(self, argv, *, allow_steering=False, cwd=None, env=None, stderr_file=None):
        if os.name != 'posix':
            raise RuntimeError('The frame supervisor needs selectable POSIX pipes')
        if type(allow_steering) is not bool:
            raise ValueError('Specify steering permission explicitly as a boolean')
        if type(argv) not in (tuple, list) or not argv or not all(type(v) is str and v for v in argv):
            raise ValueError('Provide an explicit local worker argv, not a shell command')
        if stderr_file is not None:
            try:
                regular = stat.S_ISREG(os.fstat(stderr_file.fileno()).st_mode)
            except (AttributeError, OSError, TypeError, ValueError):
                regular = False
            if not regular:
                raise ValueError('Worker diagnostics require a regular output file, not a blocking pipe')
        self._guard = Lock()
        self._allow_steering = allow_steering
        self._last_stamp = None
        self._last_digest = None
        self._retired_reason = None
        self._worker = subprocess.Popen(tuple(argv), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL if stderr_file is None else stderr_file, bufsize=0, close_fds=True, shell=False,
                                        cwd=cwd, env=env)
        try:
            for pipe in (self._worker.stdin, self._worker.stdout):
                os.set_blocking(pipe.fileno(), False)
        except BaseException:
            self.close()
            raise

    @property
    def retired_reason(self):
        return self._retired_reason

    @property
    def returncode(self):
        return self._worker.poll()

    def exchange(self, packet, *, deadline_s):
        """Return a bound response or a stop for this frame; budget includes both pipes."""
        if not isinstance(packet, RawObservation):
            raise ValueError('Expected an immutable wire observation')
        stamp, digest = packet.stamp, packet.sha256
        if not _valid_seconds(deadline_s):
            return stop_reply(stamp, digest, 'invalid_timing')
        if monotonic() >= deadline_s:
            return stop_reply(stamp, digest, 'deadline_expired')
        if not self._guard.acquire(blocking=False):
            return stop_reply(stamp, digest, 'no_decision')
        try:
            return self._exchange(packet, float(deadline_s), polling=False)
        finally:
            self._guard.release()

    def poll_review(self, poll, *, deadline_s):
        if not isinstance(poll,ReviewPoll):
            raise ValueError('Expected a typed review poll')
        if not _valid_seconds(deadline_s) or monotonic() >= deadline_s:
            return stop_reply(poll.stamp,poll.source_sha256,'deadline_expired')
        if not self._guard.acquire(blocking=False):
            return stop_reply(poll.stamp,poll.source_sha256,'review_pending')
        try:
            return self._exchange(poll,float(deadline_s),polling=True)
        finally:
            self._guard.release()

    def _exchange(self, packet, deadline, *, polling):
        stamp = packet.stamp
        digest = packet.source_sha256 if polling else packet.sha256
        if monotonic() >= deadline:
            return stop_reply(stamp, digest, 'deadline_expired')
        if self._retired_reason is not None:
            return stop_reply(stamp, digest, 'no_decision')
        last = self._last_stamp
        if polling:
            if (stamp,digest) != (last,self._last_digest):
                return stop_reply(stamp,digest,'stale_frame')
        else:
            if last is not None and (stamp.session!=last.session or stamp.frame<=last.frame or stamp.sim_us<=last.sim_us):
                return stop_reply(stamp,digest,'stale_frame')
            self._last_stamp,self._last_digest = stamp,digest
        try:
            with selectors.DefaultSelector() as selector:
                stream = _DeadlinePipes(selector, self._worker, deadline)
                if polling:
                    write_review_poll(stream,packet)
                else:
                    write_observation(stream,packet)  # Stream existing BGRA, no 34 MB join.
                stream.finish_request()
                reply = read_reply(stream, allow_steering=self._allow_steering)
                ended = stream.check_reply_tail() if reply is not None else True
                received = monotonic()
            result = resolve_reply(stamp, digest, reply, received_s=received, deadline_s=deadline,
                                   allow_steering=self._allow_steering)
            if received > deadline:
                self._retire('reply_deadline')
                return stop_reply(stamp, digest, 'deadline_expired')
            if (reply is not None and ((polling and reply.status=='candidate' and reply.lease is None)
                    or (not polling and reply.status in ('review_pending','review_rejected')))):
                self._retire('unexpected_reply_kind')
                return stop_reply(stamp,digest,'no_decision')
            if reply is None:
                self._retire('missing_reply')
            elif reply.stamp != stamp or reply.source_sha256 != digest:
                self._retire('foreign_reply')
            elif ended:
                self._retire('worker_eof')
            delivered=monotonic()
            if delivered>deadline:
                self._retire('reply_deadline')
                return stop_reply(stamp,digest,'deadline_expired')
            return resolve_reply(stamp,digest,result,received_s=delivered,deadline_s=deadline,
                                 allow_steering=self._allow_steering)
        except _FrameDeadline as exc:
            self._retire(exc.phase + '_deadline')
            return stop_reply(stamp, digest, 'deadline_expired')
        except (OSError, ValueError) as exc:
            expired = monotonic() >= deadline
            self._retire('exchange_deadline' if expired else getattr(exc, 'reason', 'invalid_wire'))
            return stop_reply(stamp, digest, 'deadline_expired' if expired else 'no_decision')
        except BaseException:
            self._retire('interrupted')  # A partially written frame must not be resumed on cancellation.
            raise

    def _retire(self, reason):
        if self._retired_reason is not None:
            return
        self._retired_reason = reason
        for pipe in (self._worker.stdin, self._worker.stdout):
            try:
                pipe.close()  # Unbuffered; no flush of queued camera bytes.
            except OSError:
                pass
        if self._worker.poll() is None:
            try:
                self._worker.terminate()  # Our Popen child only, never a process group.
            except OSError:
                pass  # The owner can inspect returncode or reap later with close().

    def close(self, *, terminate_grace_s=.05, reap_timeout_s=.15):
        """Outside the frame loop: reap the owned child, escalating to SIGKILL if needed."""
        if not _valid_seconds(terminate_grace_s) or not _valid_seconds(reap_timeout_s):
            raise ValueError('Invalid cleanup interval')
        if not self._guard.acquire(blocking=False):
            raise RuntimeError('Do not close while a frame exchange owns the pipes')
        try:
            self._retire('closed')
            try:
                return self._worker.wait(timeout=terminate_grace_s)
            except subprocess.TimeoutExpired:
                self._worker.kill()
                return self._worker.wait(timeout=reap_timeout_s)
        finally:
            self._guard.release()

    def __enter__(self):
        return self

    def __exit__(self, _type, _value, _traceback):
        self.close()


class _FrameDeadline(Exception):
    def __init__(self, phase):
        self.phase = phase


class _WireFault(ValueError):
    def __init__(self, reason):
        self.reason = reason


class _DeadlinePipes:
    """File-like view implementing the two small primitives used by carla_wire."""

    def __init__(self, selector, worker, deadline):
        self._selector = selector
        self._in_fd, self._out_fd = worker.stdin.fileno(), worker.stdout.fileno()
        self._deadline = deadline
        self._phase = 'request'
        selector.register(self._in_fd, selectors.EVENT_WRITE)
        selector.register(self._out_fd, selectors.EVENT_READ)

    def write(self, body):
        while True:
            ready = self._ready()
            if self._out_fd in ready:
                raise _WireFault('early_stdout')  # Output while request bytes are still being sent.
            if self._in_fd not in ready:
                continue
            try:
                count = os.write(self._in_fd, memoryview(body)[:_MAX_WRITE])
            except BlockingIOError:
                continue
            self._remaining()
            return count

    def finish_request(self):
        self._selector.unregister(self._in_fd)
        self._phase = 'reply'

    def read(self, length):
        if not 0 < length <= _MAX_REPLY_READ:
            raise _WireFault('unbounded_reply_read')
        while True:
            if self._out_fd not in self._ready():
                continue
            try:
                body = os.read(self._out_fd, length)
            except BlockingIOError:
                continue
            self._remaining()
            return body

    def check_reply_tail(self):
        self._remaining()
        try:
            tail = os.read(self._out_fd, 1)
        except BlockingIOError:
            return False
        self._remaining()
        if tail:
            raise _WireFault('surplus_stdout')
        return True  # Clean EOF after the complete reply is allowed once.

    def _ready(self):
        events = self._selector.select(min(1., self._remaining()))
        self._remaining()  # Readiness is not a license to act after expiry.
        return {key.fd for key, _ in events}

    def _remaining(self):
        remaining = self._deadline - monotonic()
        if remaining <= 0.:
            raise _FrameDeadline(self._phase)
        return remaining


def _valid_seconds(value):
    return isinstance(value, Real) and not isinstance(value, bool) and 0. <= value <= 1e12 and isfinite(value)
