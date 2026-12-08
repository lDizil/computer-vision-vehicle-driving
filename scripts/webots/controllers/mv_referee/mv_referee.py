"""Evaluator-only Webots controller; never connects to the model worker."""

from itertools import product
import json
from math import atan2, cos, hypot, isfinite, sin
import os
from pathlib import Path
import sys
from time import monotonic, monotonic_ns, sleep


_SCOPE = 'webots_local_physics'
_CONTACT_TOL_M = 1e-5
_SCRIPT_POSITION_TOL_M = 1e-5


def _vector(raw, count):
    values = tuple(float(v) for v in raw)
    if len(values) != count or not all(isfinite(v) for v in values):
        raise ValueError(f'Expected {count} finite Webots values')
    return values


def footprint(position, yaw, size_lwh_m, offset=(0., 0.)):
    half_x, half_y = (size / 2. for size in size_lwh_m[:2])
    c, s = cos(yaw), sin(yaw)
    corners = ((-half_x,-half_y), (half_x,-half_y), (half_x,half_y), (-half_x,half_y))
    return tuple((position[0] + c*(x+offset[0]) - s*(y+offset[1]),
                  position[1] + s*(x+offset[0]) + c*(y+offset[1])) for x,y in corners)


def _edges(vertices):
    return zip(vertices, (*vertices[1:],vertices[0]), strict=True)


def _project(xy, axis):
    values = tuple(v[0]*axis[0] + v[1]*axis[1] for v in xy)
    return min(values), max(values)


def _point_edge_distance(point, edge):
    (x0,y0),(x1,y1) = edge
    dx,dy = x1-x0,y1-y0
    fraction = min(1.,max(0.,((point[0]-x0)*dx+(point[1]-y0)*dy)/(dx*dx+dy*dy)))
    return hypot(point[0]-x0-fraction*dx,point[1]-y0-fraction*dy)


def footprint_clearance(first, second):
    """Euclidean horizontal box clearance; geometry is not the contact label."""
    axes = tuple((b[1]-a[1],a[0]-b[0]) for rect in (first,second) for a,b in _edges(rect))
    intervals = ((_project(first,axis),_project(second,axis)) for axis in axes)
    disjoint = any(a[1] < b[0] or b[1] < a[0] for a,b in intervals)
    if not disjoint:
        return 0., True
    distances = (_point_edge_distance(p,e) for a,b in ((first,second),(second,first))
                 for p,e in product(a,_edges(b)))
    return min(distances), False


def actor_position(actor, frame):
    travel = actor['travel_frames']
    if travel == 0:
        return actor['start_enu_m']
    alpha = min(1.,max(0.,(frame-actor['start_frame'])/travel))
    return tuple(a + alpha*(b-a) for a,b in zip(actor['start_enu_m'],actor['end_enu_m'],strict=True))


def stage_actor(field, actor, frame):
    # Webots' Python setter silently rejects a tuple for an SFVec3f.
    field.setSFVec3f(list(actor_position(actor,frame)))


def _assert_actor_position(actor, position, frame):
    expected = actor_position(actor,frame)
    if hypot(*(a-b for a,b in zip(position,expected,strict=True))) > _SCRIPT_POSITION_TOL_M:
        raise RuntimeError(f"Actor {actor['actor_id']} did not follow its registered pose on frame {frame}")


def common_contacts(ego_points, actor_points):
    # R2027a's contact node ID names the queried body/descendant, not the
    # opposite collider. A shared ODE point is independently seen by both.
    # Ignore possible floor points and deduplicate coincident shape contacts.
    candidates = {tuple(point) for point in ego_points if point[2] > .04 and any(
        hypot(*(a-b for a,b in zip(point,candidate,strict=True))) <= _CONTACT_TOL_M for candidate in actor_points
    )}
    return sorted(candidates)


def _state(node, dimensions, offset=(0.,0.)):
    position = _vector(node.getPosition(),3)
    orientation = _vector(node.getOrientation(),9)
    heading = atan2(orientation[3],orientation[0])
    return {'position_enu_m':position,'rotation_enu':orientation,
            'velocity_enu':_vector(node.getVelocity(),6), 'yaw_rad':heading,
            'size_lwh_m':dimensions,'footprint_xy':footprint(position,heading,dimensions,offset)}


def _contact_points(node):
    return tuple(_vector(point.getPoint(),3) for point in node.getContactPoints(True))


def terminal(frame, goal_x, deadline, corridor, ego, contacts):
    if contacts:
        return 'contact'
    x,y,z = ego['position_enu_m']
    if abs(y) > corridor or not -.1 <= z <= 1.2 or x < -1.:
        return 'off_road'
    if x >= goal_x:
        return 'goal'
    return 'timeout' if frame >= deadline else None


def _record(file, row):
    file.write(json.dumps(row,separators=(',', ':'),sort_keys=True,allow_nan=False)+'\n')
    file.flush()


def run(referee):
    attempt = Path(os.environ['MV_WEBOTS_ATTEMPT'])
    if not attempt.is_absolute() or not attempt.is_dir():
        raise ValueError('Referee requires an existing absolute MV_WEBOTS_ATTEMPT')
    policy = json.loads(referee.getCustomData())
    step = policy['step_ms']
    if step != 50 or referee.getBasicTimeStep() != step:
        raise ValueError('Unexpected fixture physics grid (expected 50 ms)')
    name,seed = policy['scenario'],policy['seed']
    if name != os.environ.get('MV_WEBOTS_SCENARIO', name) or str(seed) != os.environ.get('MV_WEBOTS_SEED', str(seed)):
        raise ValueError('Attempt identity differs from this frozen WBT')
    ego = referee.getFromDef('MV_EGO')
    actors = [(spec,referee.getFromDef(spec['actor_id'].replace('-','_').upper())) for spec in policy['actors']]
    if ego is None or any(node is None for _,node in actors):
        raise ValueError('The fixture has missing required solids')
    from_controller = [(item,node,node.getField('translation')) for item,node in actors if item['travel_frames']]
    if any(field is None for _,_,field in from_controller):
        raise ValueError('Unable to stage a registered moving actor')
    for node in (ego,*(node for _,node in actors)):
        node.enableContactPointsTracking(step,True)
    goal, deadline, corridor = (policy[k] for k in ('goal_x_m','deadline_frame','corridor_half_width_m'))
    scope = {'schema_version':1,'scope':_SCOPE,'scenario':name,'seed':seed}
    status = None
    actor_minima = {}
    frame = 0
    with (attempt/'referee.jsonl').open('x',encoding='utf-8') as stream:
        while frame < deadline:
            for item,_,field in from_controller:
                stage_actor(field,item,frame+1)
            if referee.step(step) == -1:
                break
            measured = referee.getTime()
            frame += 1
            if abs(measured-frame*step/1000.) > 1e-5:
                raise ValueError('Expected consecutive Webots simulation ticks, not wall time')
            ego_state = _state(ego,policy['ego_size_lwh_m'],policy['ego_center_from_axle_m'][:2])
            ego_points = _contact_points(ego)
            states, contacts = [], []
            for item,node in actors:
                actor = _state(node,item['size_lwh_m'])
                actor_id, kind = item['actor_id'],item['kind']
                if item['travel_frames']:
                    _assert_actor_position(item,actor['position_enu_m'],frame)
                clearance, overlap = footprint_clearance(ego_state['footprint_xy'],actor['footprint_xy'])
                actor_minima[actor_id] = min(clearance,actor_minima.get(actor_id,clearance))
                actor.update(actor_id=actor_id,type=kind,clearance_m=clearance,overlap=overlap)
                states.append(actor)
                points = common_contacts(ego_points,_contact_points(node))
                if points:
                    contacts.append({'actor_id':actor_id,'type':kind,'points_enu_m':points})
            progress = min(goal,max(0.,ego_state['position_enu_m'][0]))
            status = terminal(frame,goal,deadline,corridor,ego_state,contacts)
            contact_types = sorted({contact['type'] for contact in contacts})
            _record(stream,{**scope,'frame_id':frame,'sim_time_s':measured,'monotonic_ns':monotonic_ns(),
                            'ego':ego_state,'ego_xyz_m':ego_state['position_enu_m'],'actors':states,'contacts':contacts,
                            'contact_types':contact_types,'progress_m':progress,'terminal_status':status})
            if status is not None:
                break
    if status is None:
        raise RuntimeError('Webots stopped without a terminal referee observation')
    with (attempt/'evaluator.json').open('x',encoding='utf-8') as stream:
        _record(stream,{**scope,'status':status,'terminal_reason':status,'frame_count':frame,'sim_time_s':measured,
                        'first_contact_frame':frame if contacts else None, 'collision_types':contact_types,
                        'progress_m':progress,'route_length_m':goal,'success':status=='goal',
                        'ego_xyz_m':ego_state['position_enu_m'],'minimum_clearance_by_actor_m':actor_minima,
                        'ground_truth':'Webots ENU poses and same-step shared ODE contacts; not agent input'})
    if os.environ.get('MV_LOCKSTEP_TRACE_JOURNAL')=='1':
        try:
            _seal_driver_trace(attempt,frame)
        except (OSError,ValueError) as error:
            print(f'Could not seal terminal driver trace: {error}',file=sys.stderr,flush=True)
            referee.simulationQuit(2)
            return
    referee.simulationQuit(0)


def _seal_driver_trace(attempt, frame, *, wait_s=8.):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'mv_driver'))
    from trace_journal import recover_journal

    deadline=monotonic()+wait_s
    while True:
        try:
            rows=recover_journal(attempt/'driver-events.jsonl').rows
        except FileNotFoundError:
            rows=[]
        if len(rows)>frame:
            raise ValueError('Driver advanced beyond the referee terminal frame')
        if len(rows)==frame and (frame==1 or (rows[-2].get('next_sensor') or {}).get('frame_id')==frame):
            break
        if monotonic()>=deadline:
            raise ValueError('No matching terminal capture and previous control readback')
        sleep(.025)
    # The final sensor receipt is real; no command can have affected a tick after it.
    rows[-1].update(command={'kind':'none','id':None,'origin':'none','values':None,'applied_ns':None,'source_frame_id':None},
                    status='terminal_capture',command_applied=False,wire_sha256=None,wire_exchange_ns=None,
                    transport_status=None,dropped=False)
    for name in ('actuator','actuator_readback','next_sensor','wire_status'):
        rows[-1].pop(name,None)
    with (attempt/'trace.jsonl').open('x',encoding='utf-8') as stream:
        for row in rows:
            _record(stream,row)


if __name__ == '__main__':
    from controller import Supervisor

    run(Supervisor())
