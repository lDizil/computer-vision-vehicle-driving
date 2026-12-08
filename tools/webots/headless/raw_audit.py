"""Bounded, out-of-band Webots sensor receipt for exact shadow input ablations.

A capture is a wire-format observation, not an image export. No record carries
simulator actor truth and no replayed reply goes to an actuator. A bundle with
no capture.json is not sealed, even if some complete frames survived.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re
import stat
import sys
from tempfile import NamedTemporaryFile
from time import monotonic


REPO = Path(__file__).resolve().parents[3]
# This path is also present in the evaluator. `study` itself is not imported
# here, as the Webots runner and the Bench2Drive diagnostics share that name.
sys.path.append(str(REPO / 'scripts/bench2drive'))
from carla_wire import BODY_BYTES, FRAME_PERIOD_US, FrameStamp, RawObservation, read_observation, write_observation


SCHEMA = 'mv-webots-raw-audit-v1'
HISTORY_TICKS = 10
MAX_TARGETS = 3
MAX_FRAMES = 6
MAX_FRAME_BYTES = BODY_BYTES + 2048 + 8  # Established MVF1 header bound and prefix size.
MAX_BUNDLE_BYTES = MAX_FRAMES * MAX_FRAME_BYTES
_CONTROL_SAMPLES = ('full', 'no_direct_side_rgb', 'no_fast_boxes', 'no_independent')
_FRAME_FIELDS = {'frame_id','sim_us','observation_sha256','file_sha256','bytes'}
_MANIFEST_KEYS = {'schema','worker_manifest_sha256','seed','session','period_us','history_ticks','targets','frames'}
_SHA = re.compile(r'[0-9a-f]{64}\Z')
_IDENTIFIER = re.compile(r'[A-Za-z0-9_.:-]{1,128}\Z')
_MANIFEST_LIMIT = 12 * 1024
_MAX_LOG_BYTES = 16 * 1024 * 1024
_MAX_LOG_LINE = 128 * 1024
_MODEL_FIELDS = ('verified_model_assets','verified_alignment_backbones','verified_sparse4d',
                 'repository_sources_sha256','source_sha256','factory','backend','timed_model_version','composition','runtime',
                 'models','active_box_profile','reuse_adjacent_features','fast_pace_target_mps','mac_fast_component_mps')


class RawAuditWriter:
    def __init__(self, directory: Path, targets, worker_manifest_sha256: str, seed: int):
        self.targets = _targets(targets)
        self.frames = _required(self.targets)
        self.worker_manifest_sha256 = _digest_text(worker_manifest_sha256)
        self.seed = _counter(seed, 0, 2**32-1, 'seed')
        value=Path(directory)
        self.directory=value.parent.resolve(strict=True)/value.name
        # Refuse reuse, including existing empty directories or symlinks.
        self.directory.mkdir(mode=0o700)
        self._indices = {}
        self._anchor = None
        self._sealed = False

    def wants(self, frame_id: int) -> bool:
        return type(frame_id) is int and frame_id in self.frames

    @property
    def finished(self):
        return self.frames == self._indices.keys()

    def record(self, packet: RawObservation):
        if self._sealed:
            raise ValueError('Capture already sealed')
        if not isinstance(packet, RawObservation):
            raise ValueError('Capture requires the original immutable wire observation')
        stamp = packet.stamp
        if not self.wants(stamp.frame):
            raise ValueError('Frame is not in the preregistered pair selection')
        if stamp.frame in self._indices or (self._indices and stamp.frame <= max(self._indices)):
            raise ValueError('Capture frames must be written once in physical order')
        if self._anchor is not None:
            _grid(self._anchor, stamp)
        path = self.directory / _filename(stamp.frame)
        def produce(stream):
            sink = _HashSink(stream)
            write_observation(sink, packet)
            if not BODY_BYTES < sink.size <= MAX_FRAME_BYTES:
                raise ValueError('Complete observation outside the storage bound')
            return {'frame_id':stamp.frame,'sim_us':stamp.sim_us,'observation_sha256':packet.sha256,
                    'file_sha256':sink.digest.hexdigest(),'bytes':sink.size}
        self._indices[stamp.frame] = _publish(path, produce)
        if self._anchor is None:
            self._anchor = stamp

    def seal(self):
        if self._sealed:
            raise ValueError('Capture already sealed')
        missing = self.frames - self._indices.keys()
        if missing:
            raise ValueError(f'Cannot seal missing frames: {sorted(missing)}')
        for item in self._indices.values():
            path = self.directory / _filename(item['frame_id'])
            with _open(path, MAX_FRAME_BYTES) as stream:
                if os.fstat(stream.fileno()).st_size != item['bytes'] or _stream_hash(stream) != item['file_sha256']:
                    raise ValueError('Captured frame changed before sealing')
        manifest = {'schema':SCHEMA,'worker_manifest_sha256':self.worker_manifest_sha256,'seed':self.seed,
                    'session':self._anchor.session,'period_us':FRAME_PERIOD_US,'history_ticks':HISTORY_TICKS,
                    'targets':list(self.targets),'frames':list(self._indices.values())}
        _publish(self.directory/'capture.json', lambda stream: stream.write(_json(manifest)))
        self._sealed = True
        return manifest


class _HashSink:
    def __init__(self, stream):
        self.stream, self.digest, self.size = stream, sha256(), 0

    def write(self, data):
        sent = self.stream.write(data)
        self.size += sent
        self.digest.update(data[:sent])
        return sent


class _HashSource:
    def __init__(self, stream, limit):
        self.stream, self.digest, self.size, self.limit = stream, sha256(), 0, limit

    def read(self, n):
        chunk = self.stream.read(min(n,self.limit-self.size+1))
        self.size += len(chunk)
        if self.size > self.limit:
            raise ValueError('Wire observation exceeds its sealed size')
        self.digest.update(chunk)
        return chunk


def _publish(path, producer):
    # Publish only a closed complete file via a no-overwrite same-directory
    # hard link. The temporary file is not an evidence record.
    scratch = None
    try:
        with NamedTemporaryFile(mode='wb', dir=path.parent, prefix='.capture-', delete=False) as out:
            scratch = Path(out.name)
            result = producer(out)
            out.flush()
            os.fsync(out.fileno())
            os.fchmod(out.fileno(),0o400)
        os.link(scratch,path)
        return result
    finally:
        if scratch is not None:
            scratch.unlink(missing_ok=True)


@contextmanager
def _open(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError(f'Unexpected file type, empty file or size limit: {path.name}')
        yield stream


def _stream_hash(stream):
    out = sha256()
    for data in iter(lambda: stream.read(1024*1024),b''):
        out.update(data)
    return out.hexdigest()


def _json(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, indent=2)+'\n').encode()


def _json_load(data):
    def unique(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError('Duplicate evidence JSON key')
        return result

    def finite(value):
        raise ValueError(f'Unexpected evidence constant: {value}')

    try:
        out = json.loads(data,object_pairs_hook=unique,parse_constant=finite)
    except RecursionError as exc:
        raise ValueError('Unbounded JSON nesting in evidence') from exc
    if not isinstance(out,dict):
        raise ValueError('Expected JSON evidence object')
    return out


def _counter(value, lo, hi, name):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f'Invalid bounded integer: {name}')
    return value


def _digest_text(value):
    if not isinstance(value,str) or not _SHA.fullmatch(value):
        raise ValueError('Expected an exact lowercase SHA-256 digest')
    return value


def _targets(value):
    if type(value) not in (tuple,list) or not 1 <= len(value) <= MAX_TARGETS:
        raise ValueError('Choose one to three frozen current frames')
    values = tuple(_counter(x,HISTORY_TICKS,2**53-1,'current frame') for x in value)
    if tuple(sorted(set(values))) != values:
        raise ValueError('Current frame IDs must be unique and increasing')
    return values


def _required(targets):
    return frozenset(t for n in targets for t in (n-HISTORY_TICKS,n))


def _grid(anchor, other):
    if (other.session != anchor.session or other.frame < anchor.frame
            or other.sim_us - anchor.sim_us != (other.frame-anchor.frame)*FRAME_PERIOD_US):
        raise ValueError('Observation not on the same exact Webots 50 ms grid/session')


def _filename(frame_id):
    return f'frame-{frame_id:016d}.mvf'


@dataclass(frozen=True)
class Bundle:
    directory: Path
    session: str
    seed: int
    worker_manifest_sha256: str
    targets: tuple
    frames: tuple
    capture_sha256: str

    def frame(self, frame_id):
        item = next((row for row in self.frames if row[0]==frame_id),None)
        if item is None:
            raise ValueError('Frame absent from the capture bundle')
        frame_id, sim_us, observation_digest, file_digest, size = item
        with _open(self.directory/_filename(frame_id),MAX_FRAME_BYTES) as stream:
            if os.fstat(stream.fileno()).st_size != size:
                raise ValueError('Wire file changed size')
            source = _HashSource(stream,size)
            packet = read_observation(source)
            if packet is None or source.read(1) or source.size!=size or source.digest.hexdigest()!=file_digest:
                raise ValueError('Expected exactly one complete, unmodified wire observation')
        if packet.stamp != FrameStamp(self.session,frame_id,sim_us) or packet.sha256 != observation_digest:
            raise ValueError('Wire observation differs from its capture receipt')
        return packet

    def pair(self,target):
        if target not in self.targets or type(target) is not int:
            raise ValueError('Target not preregistered in the capture')
        return self.frame(target-HISTORY_TICKS),self.frame(target)

    def validate(self):
        for item in self.frames:
            self.frame(item[0])  # At most one packet lives during all-file validation.


def open_bundle(root: Path):
    directory=Path(root).resolve(strict=True)
    with _open(directory/'capture.json',_MANIFEST_LIMIT) as stream:
        data=stream.read(_MANIFEST_LIMIT+1)
    if len(data)>_MANIFEST_LIMIT:
        raise ValueError('Capture receipt exceeds its size bound')
    meta = _json_load(data)
    if (set(meta)!=_MANIFEST_KEYS or meta['schema']!=SCHEMA or meta['period_us']!=FRAME_PERIOD_US
            or meta['history_ticks']!=HISTORY_TICKS):
        raise ValueError('Unexpected raw capture schema or clock')
    targets = _targets(meta['targets'])
    frames = []
    anchor = None
    if type(meta['frames']) is not list or not 2 <= len(meta['frames']) <= MAX_FRAMES:
        raise ValueError('Expected a bounded raw observation index')
    for item in meta['frames']:
        if type(item) is not dict or set(item)!=_FRAME_FIELDS:
            raise ValueError('Malformed observation receipt')
        stamp=FrameStamp(meta['session'],item['frame_id'],item['sim_us'])
        if anchor is None:
            anchor=stamp
        _grid(anchor,stamp)
        size = _counter(item['bytes'],BODY_BYTES+1,MAX_FRAME_BYTES,'observation byte size')
        frames.append((stamp.frame,stamp.sim_us,_digest_text(item['observation_sha256']),_digest_text(item['file_sha256']),size))
    if (tuple(f[0] for f in frames)!=tuple(sorted(_required(targets))) or sum(f[4] for f in frames)>MAX_BUNDLE_BYTES):
        raise ValueError('Incomplete or extra frame index, or raw bundle exceeds size bound')
    expected_names = {'capture.json',*(_filename(row[0]) for row in frames)}
    actual_names = {p.name for p in directory.iterdir()}
    if actual_names!=expected_names:
        raise ValueError('An exact raw bundle contains only its sealed receipt and complete indexed frames')
    return Bundle(directory,anchor.session,_counter(meta['seed'],0,2**32-1,'seed'),
                  _digest_text(meta['worker_manifest_sha256']),targets,tuple(frames),sha256(data).hexdigest())


def _native_receipts(path):
    frames, load, seed = {}, None, None
    stream_digest = sha256()
    with _open(Path(path),_MAX_LOG_BYTES) as stream:
        total=0
        while raw:=stream.readline(_MAX_LOG_LINE+1):
            total+=len(raw)
            if len(raw)>_MAX_LOG_LINE or total>_MAX_LOG_BYTES:
                raise ValueError('Native worker log exceeds replay attestation bound')
            stream_digest.update(raw)
            tag,_separator,data=raw.partition(b' ')
            if tag==b'MV_LOADED_MODEL':
                if load is not None:
                    raise ValueError('Audit requires exactly one worker load receipt')
                load=_json_load(data)
            elif tag==b'MV_STUDY_SEED':
                if seed is not None or not re.fullmatch(rb'[0-9]{1,10}\n',data):
                    raise ValueError('Missing or repeated native seed receipt')
                seed=_counter(int(data),0,2**32-1,'worker seed')
            elif tag==b'MV_FRAME_TRACE':
                row=_json_load(data)
                stamp=FrameStamp(row.get('session'),row.get('frame'),row.get('sim_us'))
                if stamp in frames:
                    raise ValueError('Duplicate worker receipt for one frame')
                frames[stamp]=row
    if load is None or load.get('status')!='worker_factory_loaded' or seed is None:
        raise ValueError('Missing actual model load or seed receipt')
    _model_evidence(load)
    return frames,load,seed,stream_digest.hexdigest()


def _model_evidence(load):
    if load.get('schema')!='mv-native-object-time-preflight-v1' or load.get('inference_run') is not False:
        raise ValueError('Unexpected native load receipt schema')
    _digest_text(load.get('launch_manifest_sha256'))
    assets = load.get('verified_model_assets')
    if not isinstance(assets,dict) or len(assets)<7:
        raise ValueError('Native load receipt omits pinned component assets')
    for digest in assets.values():
        _digest_text(digest)
    backbones=load.get('verified_alignment_backbones')
    if not isinstance(backbones,dict) or set(backbones)!= {'vision','language'}:
        raise ValueError('Native load receipt omits a frozen alignment backbone')
    sparse=load.get('verified_sparse4d') or {}
    _digest_text(sparse.get('checkpoint_sha256'))
    runtime=load.get('runtime') or {}
    expected={'bridge','dino','geometry_boxes','geometry_road','independent_detector','pythia'}
    devices=runtime.get('model_devices') or {}
    if runtime.get('model_device')!='cpu' or set(devices)!=expected or any(v!='cpu' for v in devices.values()):
        raise ValueError('Exact raw audit uses the attested frozen CPU model')
    sources=load.get('repository_sources_sha256')
    path_prefixes=('src/hybrid_drive/','scripts/bench2drive/')
    if (not isinstance(sources,dict) or not {'scripts/bench2drive/carla_live_worker.py',
            'scripts/bench2drive/native_worker_factory.py'}<=sources.keys()
            or any(not name.startswith(path_prefixes) for name in sources)):
        raise ValueError('Native load receipt omits pinned study source code')
    if not set(_MODEL_FIELDS)<=load.keys():
        raise ValueError('Missing source or model attestation fields')
    for digest in sources.values():
        _digest_text(digest)
    adapters=load['source_sha256']
    if not isinstance(adapters,dict) or set(adapters)!= {'metric_observer','metric_preprocessing','native_cycle','trace_runtime'}:
        raise ValueError('Missing pinned runtime adapter hashes')
    for digest in adapters.values():
        _digest_text(digest)
    if not isinstance(runtime.get('system'),str) or not isinstance(runtime.get('machine'),str):
        raise ValueError('Missing actual model runtime architecture')


def _configured_model(load):
    # The optional same-payload overlay may differ by launch-manifest bytes
    # alone, not by an actual worker source, adapter, ABI, renderer or model.
    return {k:load[k] for k in _MODEL_FIELDS}


def _attached_frame(entries, packet):
    worker = entries.get(packet.stamp)
    if worker is None or worker.get('source_sha256')!=packet.sha256 or worker.get('study_mode')!='A':
        raise ValueError('Worker receipt does not bind the exact raw input and mode A')
    return worker


def _candidate_id(value):
    if not isinstance(value,str) or not _IDENTIFIER.fullmatch(value):
        raise ValueError('Unbound candidate identifier in audit')
    return value


def _bank(row):
    digest=_digest_text(row.get('fast_candidates_sha256'))
    choice=_candidate_id(row.get('fast_choice_id'))
    entries=row.get('candidate_poses')
    if not isinstance(entries,list) or not 1<=len(entries)<=8:
        raise ValueError('Missing bounded original Fast candidate geometry')
    payload=[]
    ids=set()
    for entry in entries:
        if type(entry) is not dict or set(entry)!= {'candidate_id','interval_s','ego_poses'}:
            raise ValueError('Malformed Fast candidate geometry')
        name,dt,poses = _candidate_id(entry['candidate_id']),entry['interval_s'],entry['ego_poses']
        if name in ids or not _finite(dt) or not .05<=dt<=1. or not isinstance(poses,list) or not 1<=len(poses)<=12:
            raise ValueError('Duplicate or malformed Fast candidate')
        if any(type(p) is not list or len(p)!=3 or not all(_finite(c) for c in p) for p in poses):
            raise ValueError('Nonfinite or malformed Fast pose')
        ids.add(name)
        payload.append((name,dt,poses))
    actual=sha256(json.dumps(payload,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    eligible=row.get('fast_eligible_ids')
    if (actual!=digest or choice not in ids or not isinstance(eligible,list)
            or not {_candidate_id(k) for k in eligible}<=ids or len(eligible)!=len(set(eligible)) or choice not in eligible):
        raise ValueError('Fast choice, eligibility or bank digest does not match the recorded plan')
    return (digest,choice,tuple(eligible))


def _finite(value):
    try:
        return type(value) in (int,float) and isfinite(value)
    except OverflowError:
        return False


def _arms(row, bank):
    payload=row.get('input_ablation')
    if not isinstance(payload,dict) or payload.keys()!=set(_CONTROL_SAMPLES):
        raise ValueError('No verified input-ablation diagnostic on the requested target')
    eligible=set(bank[2])
    result={}
    for name in _CONTROL_SAMPLES:
        arm=payload[name]
        if not isinstance(arm,dict):
            raise ValueError('Malformed native arm receipt')
        order=arm.get('order')
        selected=arm.get('selected_id')
        margins=arm.get('shared_margins')
        independent=arm.get('independent_margins')
        if (not isinstance(order,list) or set(map(_candidate_id,order))!=eligible or len(order)!=len(eligible)
                or selected!=order[0] or not isinstance(margins,dict) or not eligible<=margins.keys()
                or not all(_finite(v) for v in margins.values())
                or independent is not None and (not isinstance(independent,dict) or set(independent)!=set(margins)
                                                 or not all(_finite(v) for v in independent.values()))):
            raise ValueError('Arm did not report one native ranking of the identical eligible Fast bank')
        if name=='no_independent' and (independent is not None or arm.get('independent_status')!='independent_ablation'):
            raise ValueError('Independent source still reached the supposedly disabled ranking arm')
        result[name]={k:arm[k] for k in ('order','selected_id','shared_margins','independent_margins','independent_status')}
    return result


def attest_replay(bundle: Bundle,target: int,source_log: Path,replay_log: Path,*, replay_manifest_sha256=None,
                  allow_late_shadow=False):
    """Check the exact captured input, both pipeline attestations and the Fast bank.

    Offline validation of existing log files; this function never opens a worker.
    A separately supplied replay manifest hash can permit nonsemantic overlay
    metadata only, as all verified runtime/model/source fields still must match.
    An explicit diagnostic can retain a complete ranking after a protective stop.
    """
    before,current=bundle.pair(target)
    original,source,source_seed,source_log_sha=_native_receipts(source_log)
    rerun,actual,replay_seed,replay_log_sha=_native_receipts(replay_log)
    wanted=(bundle.worker_manifest_sha256 if replay_manifest_sha256 is None
            else _digest_text(replay_manifest_sha256))
    if source['launch_manifest_sha256']!=bundle.worker_manifest_sha256 or actual['launch_manifest_sha256']!=wanted:
        raise ValueError('Model launch manifest does not match its wire capture or explicitly frozen replay')
    if source_seed!=bundle.seed or replay_seed!=bundle.seed:
        raise ValueError('Original and replay worker seed do not match the capture')
    if _configured_model(source)!=_configured_model(actual):
        raise ValueError('Replay payload differs in model assets, pinned source bytes or CPU runtime')
    _attached_frame(original,before)
    warm=_attached_frame(rerun,before)
    record=_attached_frame(rerun,current)
    if (set(rerun)!={before.stamp,current.stamp} or warm.get('worker_status')!='missing_history'
            or warm.get('status')!='no_decision'):
        raise ValueError('Replay did not start with the actual retained predecessor on a fresh worker')
    bank=_bank(_attached_frame(original,current))
    if _bank(record)!=bank:
        raise ValueError('Replay did not reproduce the original ordered Fast geometry, eligibility and choice')
    late=allow_late_shadow and record.get('status')=='deadline_expired'
    if record.get('status')!='candidate' and not late:
        raise ValueError('Replay requires a candidate or explicit late shadow attestation')
    if record.get('trigger')!='disabled' or record.get('lease') is not None:
        raise ValueError('Input audit changed control authority instead of remaining Fast-only')
    if late:
        wall=record.get('worker_wall_s')
        control=record.get('control')
        if (record.get('worker_status')!='fast_only' or record.get('selected_id') is not None
                or not _finite(wall) or wall<=0 or type(control) is not list
                or not all(_finite(value) for value in control) or control!=[0.,0.,1.]):
            raise ValueError('Late shadow requires a protective stop with no selected candidate')
    elif record.get('selected_id')!=bank[1]:
        raise ValueError('Input audit changed control authority instead of remaining Fast-only')
    return {'scope':'webots_local_late_shadow_only' if late else 'webots_local_shadow_same_input_bank',
            'actuation_in_scope':False,'target_frame':target,
            'history_frame':before.stamp.frame,'capture_sha256':bundle.capture_sha256,
            'source_worker_log_sha256':source_log_sha,'replay_worker_log_sha256':replay_log_sha,
            'source_observation_sha256':current.sha256,'history_observation_sha256':before.sha256,
            'source_manifest_sha256':bundle.worker_manifest_sha256,'replay_manifest_sha256':wanted,'seed':bundle.seed,
            'fast_candidates_sha256':bank[0],'fast_choice_id':bank[1],'fast_eligible_ids':list(bank[2]),
            'arms':_arms(record,bank),**({'worker_wall_s':wall} if late else {}),
            'limitations':'Shadow ranking only; direct lateral RGB and direct Fast boxes '
              'are ablated, not their indirect effects on the frozen plan. No actuation, contact or timing result.'
              + (' Ranking completed beyond the command budget.' if late else '')}


def exchange_pair(bundle: Bundle, target: int, supervisor, *, startup_s=90., frame_s=35.):
    """Feed only the exact existing two packets to an audited fresh local worker.

    The caller owns a trusted FrameSupervisor configured for A/audit-frame and
    captures its stderr. There is deliberately no command callback or return
    value. Audit results depend on subsequent `attest_replay` proof.
    """
    for sec in (startup_s,frame_s):
        if not _finite(sec) or not 0 < sec <= 120.:
            raise ValueError('Audit transport budget must be positive and bounded')
    before,current=bundle.pair(target)
    for i,(packet,budget) in enumerate(((before,startup_s),(current,frame_s))):
        reply=supervisor.exchange(packet,deadline_s=monotonic()+budget)
        if (supervisor.retired_reason is not None or reply.stamp!=packet.stamp or reply.source_sha256!=packet.sha256
                or reply.status!=('no_decision' if i==0 else 'candidate') or reply.lease is not None):
            raise ValueError('Raw audit worker did not acknowledge a fresh bound observation')


def native_launcher_replay(bundle: Bundle,target: int,launcher: Path,manifest: Path,output: Path):
    """Use exactly this repository's trusted existing native launcher for a local replay."""
    from carla_frame_supervisor import FrameSupervisor

    fixed_launcher = REPO/'scripts/bench2drive/native_worker_launcher.py'
    if launcher.resolve(strict=True)!=fixed_launcher.resolve(strict=True) or not manifest.is_absolute():
        raise ValueError('Use the trusted project worker launcher and its absolute native manifest')
    with _open(manifest,32*1024) as handle:
        digest=_stream_hash(handle)
    if digest!=bundle.worker_manifest_sha256:
        raise ValueError('The launch manifest does not match the captured Linux/A profile')
    if type(target) is not int or target not in bundle.targets:
        raise ValueError('Target not preregistered in the capture')
    argv = [str(fixed_launcher),'--worker','--manifest',str(manifest),'--session',bundle.session,
            '--rear-axle-in-actor-ue-m','-1.25','0','-.36','--pinhole-verified','--reply-budget-s','25',
            '--slow-budget-s','4','--study-mode','A','--study-seed',str(bundle.seed),
            '--trace-frames','--study-capture-bank','--study-audit-frame',str(target),
            '--steering-calibration','2.85','.55','0','9']
    fd=os.open(output,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'wb') as log:
        with FrameSupervisor(argv,allow_steering=True,stderr_file=log) as worker:
            exchange_pair(bundle,target,worker)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    stage=parser.add_subparsers(dest='stage',required=True)
    validate=stage.add_parser('validate',help='stream-validate each sealed raw input, no models')
    attest=stage.add_parser('attest',help='match original and replay receipts; does not launch a worker')
    replay=stage.add_parser('replay',help='run the trusted native launcher against one pair; discard all commands')
    for command in (validate,attest,replay):
        command.add_argument('--capture',type=Path,required=True)
    attest.add_argument('--target',type=int,required=True)
    attest.add_argument('--source-log',type=Path,required=True)
    attest.add_argument('--replay-log',type=Path,required=True)
    attest.add_argument('--replay-manifest-sha256')
    attest.add_argument('--allow-late-shadow',action='store_true',
                        help='admit bare rankings after a protective deadline stop, never commands')
    attest.add_argument('--output',type=Path,required=True)
    replay.add_argument('--target',type=int,required=True)
    replay.add_argument('--manifest',type=Path,required=True)
    replay.add_argument('--output-log',type=Path,required=True)
    args=parser.parse_args(argv)
    try:
        capture=open_bundle(args.capture)
        if args.stage=='validate':
            capture.validate()
            print(json.dumps({'scope':SCHEMA,'capture_sha256':capture.capture_sha256,
                              'validated_frames':len(capture.frames),'targets':capture.targets},sort_keys=True))
        elif args.stage=='attest':
            report=attest_replay(capture,args.target,args.source_log,args.replay_log,
                                 replay_manifest_sha256=args.replay_manifest_sha256,
                                 allow_late_shadow=args.allow_late_shadow)
            _publish(args.output,lambda stream: stream.write(_json(report)))
        else:
            native_launcher_replay(capture,args.target,REPO/'scripts/bench2drive/native_worker_launcher.py',
                                   args.manifest,args.output_log)
    except (OSError,ValueError,TypeError,KeyError) as error:
        parser.exit(2,f'Webots raw audit: {error}\n')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
