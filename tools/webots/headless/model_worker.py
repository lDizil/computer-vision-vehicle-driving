"""One-use model endpoint for the separately sandboxed Linux Webots process."""

import argparse
import json
from os import chmod, geteuid, uname
from pathlib import Path
import socket
import subprocess
import sys
import tempfile


REPO = Path(__file__).resolve().parents[3]
HANDSHAKE = Path('/bridge')
WORKER_SCRIPTS = REPO / 'scripts/bench2drive'
sys.path.insert(0, str(WORKER_SCRIPTS))
import native_worker_launcher as launcher
from native_worker_factory import FACTORY, WORKER_PATH, read_manifest, verify_repository_sources


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--manifest', required=True, type=Path)
    startup = parser.add_mutually_exclusive_group(required=True)
    startup.add_argument('--preflight', action='store_true')
    startup.add_argument('--mode', choices=tuple('ABCD'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--paced', action='store_true')
    args = parser.parse_args(argv)
    verify_container()
    manifest = args.manifest.resolve(strict=True)
    declared, digest = read_manifest(manifest)
    if not declared.get('linux_candidate') or Path(declared['repository']) != REPO:
        raise ValueError('This sandbox is only for the explicit Linux CPU model bundle')
    if launcher._host_status(uname().sysname, uname().machine, declared['runtime'], linux=True) != 'explicit_linux_candidate':
        raise ValueError('Model manifest, kernel and userspace architecture differ')
    verify_repository_sources(declared)
    launcher._read_scope(declared, manifest, REPO)
    python = declared['python']
    if args.preflight:
        return with_environment(python, manifest, digest, ['-c', launcher._PREFLIGHT])
    if not 0 <= args.seed < 2**32:
        raise ValueError('seed outside the worker wire contract')
    worker = [str(REPO / WORKER_PATH), '--factory', FACTORY, '--session', 'mv-webots-local-r2027a',
              '--rear-axle-in-actor-ue-m', '-1.25', '0', '-0.36', '--pinhole-verified',
              '--reply-budget-s', '8', '--slow-budget-s', '.3' if args.paced else '4',
              '--study-mode', args.mode, '--study-seed', str(args.seed), '--trace-frames', '--study-capture-bank',
              '--steering-calibration', '2.85', '.55', '0', '9']
    if not args.paced:
        worker += ['--same-frame-wait-s', '3.8', '--paused-simulator']
    return serve(python, manifest, digest, args.mode, args.seed, args.paced, worker)


def verify_container():
    if uname().sysname != 'Linux' or uname().machine != 'x86_64' or geteuid() != 65534:
        raise ValueError('Expected Linux amd64 sandbox user 65534')
    fields = dict(line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines() if ':' in line)
    if (fields.get('NoNewPrivs', '').strip() != '1' or fields.get('Seccomp', '').strip() != '2'
            or any(int(fields[name].strip(), 16) != 0 for name in ('CapEff', 'CapBnd'))):
        raise ValueError('Model requires the non-privileged seccomp profile with no ambient capabilities')
    if {name for _, name in socket.if_nameindex()} != {'lo'}:
        raise ValueError('Model container must not have a non-loopback network interface')
    for path in ('/study', '/evaluation', '/var/run/docker.sock', '/run/containerd/containerd.sock', '/tmp/.X11-unix'):
        if Path(path).exists():
            raise ValueError(f'Unexpected evaluator, display or container API mount: {path}')
    mounts = {line.split()[4]: line.split()[5].split(',') for line in Path('/proc/self/mountinfo').read_text().splitlines()}
    for path in ('/', str(REPO), '/models', '/profile.json'):
        if 'ro' not in mounts.get(path, ()):
            raise ValueError(f'Model file system input is not read-only: {path}')


def with_environment(python, manifest, digest, args, **pipes):
    with tempfile.TemporaryDirectory(prefix='mv-oci-model-', dir='/tmp') as tmp:
        scratch = Path(tmp)
        for name in ('home', 'tmp', 'cache', 'pycache'):
            (scratch / name).mkdir()
        env = launcher._clean_environment(REPO, manifest, digest, scratch)
        return subprocess.run([python, '-B', '-P', '-s', '-u', *args], env=env, cwd=scratch,
                              close_fds=True, check=False, **pipes).returncode


def serve(python, manifest, digest, mode, seed, paced, worker):
    import contextlib

    with contextlib.ExitStack() as stack:
        listeners = []
        for name in ('frames.sock', 'diagnostics.sock'):
            path = HANDSHAKE / name
            sock = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
            sock.bind(str(path))
            stack.callback(path.unlink, missing_ok=True)
            chmod(path, 0o666)
            sock.listen(1)
            sock.settimeout(180)
            listeners.append(sock)
        # The authenticated host starts a private, fresh bridge directory for each episode.
        status = {'mode': mode, 'seed': seed, 'paced': paced, 'worker_manifest_sha256': digest}
        with (HANDSHAKE / 'preparing.json').open('x') as out:
            json.dump(status, out, sort_keys=True)
        (HANDSHAKE / 'preparing.json').rename(HANDSHAKE / 'ready.json')
        stack.callback((HANDSHAKE / 'ready.json').unlink, missing_ok=True)
        wire = stack.enter_context(listeners[0].accept()[0])
        diagnostic = stack.enter_context(listeners[1].accept()[0])
        for listener in listeners:
            listener.close()
        return with_environment(python, manifest, digest, worker, stdin=wire, stdout=wire, stderr=diagnostic)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f'Webots model endpoint: {error}')
