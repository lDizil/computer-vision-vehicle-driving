"""Deterministic, local Webots R2027a driving fixtures; never starts Webots."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import atan2, cos, pi, radians, sin
from pathlib import Path
import re
import sys
from urllib.request import urlopen


BENCH2DRIVE = Path(__file__).resolve().parents[1] / 'bench2drive'
if str(BENCH2DRIVE) not in sys.path:
    sys.path.insert(0, str(BENCH2DRIVE))
from carla_wire import CAMERA_NAMES, HEIGHT, WIDTH, camera_geometry


WEBOTS_RELEASE = 'R2027a'
ASSET_REVISION = 'e7ce8f4'
ASSET_BASE = f'https://raw.githubusercontent.com/cyberbotics/webots/{ASSET_REVISION}/projects/vehicles/protos/abstract/'
ASSET_SHA256 = {
    'Car.proto': '19a5ca55480cafb376c8110120c324070a2487d37a75a9db7b09a41499570779',
    'AckermannVehicle.proto': '73ea0024baa1b778569393239ae06a88043f941cdda92052132f064e2eae12a0',
    'VehicleWheel.proto': 'a81c4dd32de28d4bcedb7c450e2cdb27cf0a518fd03789c2c850ea46829c6515',
    'VehicleLights.proto': '51257ccf5a49aeccbd132015cdd8a7ea5d4f72de959a7dc3ca4c4a6473503a09',
    'GenericTireAppearance.proto': '53e21515578aefe18bbd0a87794b6d342b36d945e9475d79121ff1d15ebaafe3',
    'GenericTireAppearance/textures/tire_texture_base_color.jpg': 'e6547b480c91e0b1088b40f7e00044d066b01b3a56840a26740e8e345be5ac0c',
    'GenericTireAppearance/textures/tire_texture_normal.jpg': '161e0e829a11c36f3d05ed55dfc887447c70706a7a6befa50898f6b078ceb4a6',
    'GenericTireAppearance/textures/tire_texture_occlusion.jpg': '55a8799316330118a25581bdcc68dc6902a57ca08eaf597556dff71ddd4c9a72',
    'GenericTireAppearance/textures/tire_texture_roughness.jpg': 'a37bd061759b99b701f2a1fe4581de634dca0ac2d93047613dc87a0cf3916035',
}
_ASSET_MAX_BYTES = 192 * 1024
STEP_MS = 50
WHEEL_RADIUS_M = .36
WHEELBASE_M = 2.85
STEERING_LIMIT_RAD = .55
REAR_AXLE_IN_ACTOR_UE_M = (-1.25, 0., -WHEEL_RADIUS_M)
GPS, IMU, ACCEL = 'MV_GPS', 'MV_IMU', 'MV_ACCEL'
CAR_SIZE_LWH_M = (4.50, 1.90, 1.10)
CAR_CENTER_FROM_AXLE_M = (1.25, 0., .54)
LEGACY_SCENARIOS = ('open', 'pedestrian-clear', 'pedestrian-occluded', 'side-crossing',
                    'pedestrian-occluded-mirror', 'contact-check', 'calibration')
LINUX_CONFLICTS = ('slanted-walkway', 'staggered-crossings', 'side-lane-merge', 'long-vehicle-crossing')
LINUX_CONTROLS = ('parallel-lane-flow',)
SCENARIOS = (*LEGACY_SCENARIOS, *LINUX_CONFLICTS, *LINUX_CONTROLS)


@dataclass(frozen=True)
class ActorSpec:
    actor_id: str
    kind: str
    start_enu_m: tuple
    end_enu_m: tuple
    size_lwh_m: tuple
    yaw_rad: float = 0.
    start_frame: int = 0
    travel_frames: int = 0


@dataclass(frozen=True)
class ScenarioSpec:
    scenario: str
    seed: int
    goal_x_m: float
    deadline_frame: int
    corridor_half_width_m: float
    actors: tuple = ()
    landmarks: tuple = ()

    @property
    def route_waypoints_enu(self):
        return ((0., 0.), (self.goal_x_m, 0.))


def scenario_spec(scenario, seed):
    if scenario not in SCENARIOS or type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise ValueError('Expected a registered scenario and a nonnegative signed-32-bit seed')
    if scenario not in LEGACY_SCENARIOS:
        return _linux_scenario(scenario, seed)
    shift = (seed % 5 - 2) * 4
    spec = ScenarioSpec(scenario, seed, 24., 240, 1.8)
    if scenario == 'calibration':
        return ScenarioSpec(scenario, seed, 12., 50, 1.8, landmarks=(
            ('red', (10., 2.3, 1.65), (1., 0., 0.)),
            ('green', (10., .0, 1.65), (0., 1., 0.)),
            ('blue', (10., -2.3, 1.65), (0., 0., 1.)),
        ))
    if scenario == 'contact-check':
        point = (7., 0., .8)
        return ScenarioSpec(scenario, seed, 12., 140, 1.8, (
            ActorSpec('barrier', 'static', point, point, (.45, 1.55, 1.6)),
        ))
    if scenario == 'side-crossing':
        return ScenarioSpec(scenario, seed, 26., 240, 1.8, (
            ActorSpec('cross-car', 'vehicle', (15., 8., .7), (15., -8., .7), (3.9, 1.75, 1.4), -pi/2, 45+shift, 92),
        ))
    if scenario == 'open':
        return spec
    mirror = scenario == 'pedestrian-occluded-mirror'
    sign = -1. if mirror else 1.
    x = 19. if mirror else 12.5 if scenario == 'pedestrian-clear' else 15.5
    start = 51 if mirror else 34 if scenario == 'pedestrian-clear' else 41
    actors = [ActorSpec('cross-person', 'pedestrian', (x, sign * 4., .86), (x, -sign * 4.5, .86),
                        (.52, .48, 1.72), -sign*pi/2, start+shift, 90 if mirror else 82)]
    if scenario != 'pedestrian-clear':
        point = (x - (3.1 if mirror else 2.8), sign*3.1, 1.10)
        actors.append(ActorSpec('parked-van', 'vehicle', point, point, (4.1, 1.8, 2.2)))
    return ScenarioSpec(scenario, seed, 27. if mirror else spec.goal_x_m, 240, 1.8, tuple(actors))


def _linux_scenario(scenario, seed):
    # Freeze bounded geometry and actor phase independently of results. An
    # unsigned seed is not a relabelled copy of the old modulo-five timing.
    draw = sha256(f'mv-webots-linux-holdout-v1/{scenario}/{seed}'.encode('ascii')).digest()
    offset_x = (draw[0] % 17 - 8) * .10
    offset_y = (draw[1] % 9 - 4) * .07
    start_shift = draw[2] % 15 - 7
    duration_shift = draw[3] % 11 - 5

    def moving(name, kind, start, end, size, onset, duration):
        sx, sy = start
        ex, ey = end
        z = size[2] / 2.
        return ActorSpec(name, kind, (sx+offset_x,sy+offset_y,z), (ex+offset_x,ey+offset_y,z), size,
                         atan2(ey-sy,ex-sx), onset+start_shift, duration+duration_shift)

    person = (.52, .48, 1.72)
    if scenario == 'slanted-walkway':
        actors = (moving('oblique-pedestrian','pedestrian',(10.8,4.2),(15.6,-4.1),person,44,100),)
        goal = 24.
    elif scenario == 'staggered-crossings':
        actors = (moving('west-pedestrian','pedestrian',(10.3,4.),(10.3,-4.2),person,38,77),
                  moving('east-pedestrian','pedestrian',(18.7,-4.1),(18.7,4.2),person,66,85))
        goal = 27.
    elif scenario == 'side-lane-merge':
        actors = (moving('merging-car','vehicle',(6.2,-4.7),(19.6,0.),(4.35,1.8,1.45),49,105),)
        goal = 27.
    elif scenario == 'long-vehicle-crossing':
        actors = (moving('junction-van','vehicle',(18.5,7.8),(15.7,-7.2),(6.1,2.1,2.55),51,91),)
        goal = 26.
    else:
        # A visible vehicle moves parallel, not through the ego corridor.
        actors = (moving('parallel-car','vehicle',(2.4,6.85),(21.,6.85),(4.1,1.78,1.46),26,129),)
        goal = 24.
    return ScenarioSpec(scenario,seed,goal,240,1.8,actors)


def _checked_asset(root, name):
    path = root / name
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= _ASSET_MAX_BYTES:
        raise ValueError(f'Missing bounded Webots asset: {name}; use --prepare-assets first')
    if sha256(path.read_bytes()).hexdigest() != ASSET_SHA256[name]:
        raise ValueError(f'Unexpected SHA-256 for Webots asset: {name}')
    return path


def verify_assets(root):
    root = Path(root).resolve(strict=True)
    for name in ASSET_SHA256:
        _checked_asset(root, name)
    return root


def prepare_assets(root):
    root = Path(root).resolve()
    for name, digest in ASSET_SHA256.items():
        path = root / name
        if path.exists():
            _checked_asset(root, name)
            continue
        with urlopen(ASSET_BASE + name, timeout=15) as response:
            if response.geturl() != ASSET_BASE + name:
                raise ValueError(f'Unexpected Webots asset source: {name}')
            data = response.read(_ASSET_MAX_BYTES + 1)
        if len(data) > _ASSET_MAX_BYTES or sha256(data).hexdigest() != digest:
            raise ValueError(f'Unexpected Webots release asset contents: {name}')
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as handle:
            handle.write(data)
    return verify_assets(root)


def rig_cameras():
    rear_x, _, rear_z = REAR_AXLE_IN_ACTOR_UE_M
    stock = camera_geometry()
    if any(row[4] != 0. for row in stock):
        raise ValueError('Webots stock port must match the pinned zero-pitch six-camera rig')
    return tuple((name, (x-rear_x, -y, z+rear_z), radians(-yaw), radians(fov))
                 for name, (x, y, z, yaw, _, fov) in zip(CAMERA_NAMES, stock, strict=True))


def _vec(values):
    return ' '.join(f'{v:.12g}' for v in values)


def _shape(dimensions, color):
    return (f'Shape {{ appearance PBRAppearance {{ baseColor {_vec(color)} roughness 1 metalness 0 }} '
            f'geometry Box {{ size {_vec(dimensions)} }} }}')


def _box(position, dimensions, color):
    return f'Pose {{ translation {_vec(position)} children [ {_shape(dimensions, color)} ] }}'


def _lane_strip(center, yaw, length, width, color):
    return (f'Pose {{ translation {_vec(center)} rotation 0 0 1 {yaw:.12g} '
            f'children [ {_shape((length,width,.012),color)} ] }}')


def _linux_road_marks(spec):
    if spec.scenario in ('slanted-walkway', 'staggered-crossings'):
        paint = (.66,.68,.67)
        for actor in spec.actors:
            ax,ay,_ = actor.start_enu_m
            bx,by,_ = actor.end_enu_m
            c,s = cos(actor.yaw_rad),sin(actor.yaw_rad)
            for n in range(-5,6):
                # Stripe centres follow the angled crossing; no collision body.
                center = ((ax+bx)/2+n*.53*c,(ay+by)/2+n*.53*s,.008)
                yield _lane_strip(center,actor.yaw_rad,.24,.70,paint)
    else:
        actor = spec.actors[0]
        x,y,_ = actor.start_enu_m
        end_x,end_y,_ = actor.end_enu_m
        if spec.scenario == 'long-vehicle-crossing':
            yield _lane_strip(((x+end_x)/2,(y+end_y)/2,.001),actor.yaw_rad,24.,5.8,(.225,.225,.238))
        elif spec.scenario == 'side-lane-merge':
            yield _lane_strip(((x+end_x)/2,(y+end_y)/2,.001),actor.yaw_rad,20.,3.2,(.225,.225,.238))
        else:
            yield _lane_strip((13.,y,.001),0.,65.,3.1,(.225,.225,.238))
            yield _lane_strip((13.,(y+1.8)/2,.009),0.,65.,.12,(.72,.74,.76))


def _static_solid(tag, position, dimensions, color):
    return (f'DEF {tag} Solid {{ translation {_vec(position)} name "{tag.lower()}" '
            f'children [ {_shape(dimensions, color)} ] boundingObject Box {{ size {_vec(dimensions)} }} }}')


def _actor_node(actor):
    tag = actor.actor_id.upper().replace('-', '_')
    size = _vec(actor.size_lwh_m)
    if actor.kind == 'pedestrian':
        # A visible human-sized moving fixture, not an original Webots asset.
        body = ' '.join(_box(pos, dims, color) for pos, dims, color in (
            ((0.,0.,.20),(.29,.40,.65),(.20,.35,.85)),
            ((0.,0.,.63),(.25,.25,.27),(.84,.59,.40)),
            ((0.,.12,-.46),(.22,.15,.68),(.11,.12,.17)),
            ((0.,-.12,-.46),(.22,.15,.68),(.11,.12,.17)),
            ((0.,.225,.17),(.21,.10,.55),(.22,.38,.84)),
            ((0.,-.225,.17),(.21,.10,.55),(.22,.38,.84)),
        ))
    else:
        body = _shape(actor.size_lwh_m, (.29,.39,.45) if actor.kind == 'vehicle' else (.83,.25,.09))
    return (f'DEF {tag} Solid {{ translation {_vec(actor.start_enu_m)} rotation 0 0 1 {actor.yaw_rad:.12g} '
            f'name {json.dumps(actor.actor_id)} children [ {body} ] boundingObject Box {{ size {size} }} }}')


def _car(driver, spec):
    optical_nodes = [
        f'Camera {{ name "{name}" translation {_vec(xyz)} rotation 0 0 1 {yaw:.12g} '
        f'width {WIDTH} height {HEIGHT} fieldOfView {fov:.12g} near 0.05 projection "planar" }}'
        for name, xyz, yaw, fov in rig_cameras()
    ]
    nav_nodes = [f'GPS {{ name "{GPS}" }}', f'InertialUnit {{ name "{IMU}" }}', f'Accelerometer {{ name "{ACCEL}" }}']
    chassis = ' '.join((_box((1.25,0.,.29), (4.50,1.90,.57), (.13,.21,.33)),
                       _box((1.24,0.,.78), (2.26,1.69,.55), (.14,.22,.35)),
                       _box((2.26,0.,.83), (.15,1.6,.41), (.04,.09,.13))))
    wheels = '\n'.join(f'  wheel{end}{side} VehicleWheel {{ name "{end.lower()} {side.lower()} wheel" '
                       f'wheelSide {"TRUE" if side=="Left" else "FALSE"} tireRadius {WHEEL_RADIUS_M} '
                       'thickness 0.22 subdivision 20 rimBeamThickness 0.1 rimBeamOffset 0.0 '
                       'contactMaterial "mv_tire" boundingObject TRUE physics Physics { density -1 mass 15 } }'
                       for end in ('Front', 'Rear') for side in ('Left', 'Right'))
    route_args = json.dumps(json.dumps({'start_x_m': 0., 'finish_x_m': spec.goal_x_m, 'center_y_m': 0.},
                                       separators=(',', ':'), sort_keys=True))
    return f'''DEF MV_EGO Car {{
  name "mv-ego"
  controller "{driver}"
  controllerArgs [ {route_args} ]
  supervisor FALSE
  synchronization TRUE
  window "<none>"
  translation 0 0 {WHEEL_RADIUS_M}
  rotation 0 0 1 0
  wheelbase {WHEELBASE_M}
  trackFront 1.59
  trackRear 1.59
  minSteeringAngle -0.75
  maxSteeringAngle 0.75
  suspensionFrontSpringConstant 45000
  suspensionRearSpringConstant 45000
  suspensionFrontDampingConstant 6500
  suspensionRearDampingConstant 6500
  engineSound ""
  engineType "electric"
  type "traction"
  gearRatio [ -8 8 ]
  brakeCoefficient 700
  engineMaxTorque 240
  maxVelocity 12
{wheels}
  extensionSlot [ {chassis} {' '.join((*optical_nodes,*nav_nodes))} ]
  boundingObject Pose {{ translation {_vec(CAR_CENTER_FROM_AXLE_M)} children [ Box {{ size {_vec(CAR_SIZE_LWH_M)} }} ] }}
  physics Physics {{ density -1 mass 1450 centerOfMass [ 1.3 0 0.12 ] }}
}}'''


def render_world(scenario, seed, proto_root, *, driver='mv_driver'):
    spec = scenario_spec(scenario, seed)
    root = verify_assets(proto_root)
    if not isinstance(driver, str) or re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', driver) is None:
        raise ValueError('Expected a local Webots driver controller name')
    payload = asdict(spec)
    payload['step_ms'] = STEP_MS
    payload['ego_size_lwh_m'] = CAR_SIZE_LWH_M
    payload['ego_center_from_axle_m'] = CAR_CENTER_FROM_AXLE_M
    config = json.dumps(json.dumps(payload, separators=(',', ':'), sort_keys=True))
    parts = [f'''#VRML_SIM {WEBOTS_RELEASE} utf8
EXTERNPROTO {json.dumps(str(root/'Car.proto'))}
EXTERNPROTO {json.dumps(str(root/'VehicleWheel.proto'))}
WorldInfo {{
  title "MV local physics: {spec.scenario}"
  basicTimeStep {STEP_MS}
  coordinateSystem "ENU"
  gpsCoordinateSystem "local"
  randomSeed {seed}
  optimalThreadCount 1
  FPS 20
  ERP 0.25
  CFM 0.00005
  contactProperties [
    ContactProperties {{ material1 "mv_tire" material2 "mv_asphalt" coulombFriction [ 1.25 ]
      softERP 0.6 softCFM 0.00001 bounce 0 bumpSound "" rollSound "" slideSound "" }}
    ContactProperties {{ material1 "default" material2 "default" bounce 0 bumpSound "" rollSound "" slideSound "" }}
  ]
}}
Viewpoint {{ orientation 1 0 0 0.42 position 10 -14 28 }}
Background {{ skyColor [ 0.36 0.53 0.72 ] }}
DirectionalLight {{ direction -0.25 0.35 -1 ambientIntensity 0.66 intensity 0.95 castShadows FALSE }}
DEF MV_GROUND Solid {{
  translation 8 0 0
  name "mv-ground"
  contactMaterial "mv_asphalt"
  children [ {_box((0.,0.,-.5),(100., 60., 1.), (.24, .33, .24))} ]
  boundingObject Plane {{ size 100 60 }}
}}
{_box((13.,0.,-.009),(65.,7.2,.018),(.22,.22,.235))}
{_box((13.,-.05,.003),(65.,.085,.006),(.72,.65,.38))}
{_box((13.,3.31,.003),(65.,.11,.006),(.75,.78,.81))}
{_box((13.,-3.31,.003),(65.,.11,.006),(.75,.78,.81))}
''']
    for x in range(-9, 43, 3):
        parts.append(_box((float(x),1.72,.002),(1.2,.085,.004),(.7,.74,.76)))
    if spec.scenario not in LEGACY_SCENARIOS:
        parts.extend(_linux_road_marks(spec))
    elif spec.scenario not in ('open', 'calibration', 'contact-check'):
        cross_x = spec.actors[0].start_enu_m[0]
        if spec.scenario == 'side-crossing':
            parts.append(_box((cross_x,0.,-.006),(5.5,23.,.012),(.225,.225,.238)))
        else:
            parts.extend(_box((cross_x,n*.54,.004),(.54,.24,.008),(.66,.68,.67)) for n in range(-5, 6))
    for x,y,z in ((-6.,-7.,2.),(7.,-8.,2.),(24.,-8.3,2.),(-4.,8.,1.4),(28.,8.,1.9),(37.,10.,2.8)):
        parts.append(_box((x,y,z),(4.5,2.1,2*z),(.43+(x % 3)*.07,.39,.34)))
    for name, point, color in spec.landmarks:
        parts.append(f'DEF CAL_{name.upper()} ' + _box(point, (.04,.34,.34), color))
    parts.extend(_actor_node(actor) for actor in spec.actors)
    parts.extend((_car(driver,spec), f'''DEF MV_REFEREE Robot {{
  name "mv-referee"
  controller "mv_referee"
  supervisor TRUE
  synchronization TRUE
  customData {config}
}}'''))
    return '\n'.join(parts) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--proto-root', type=Path, required=True)
    parser.add_argument('--prepare-assets', action='store_true', help='download only pinned official Webots-used assets')
    parser.add_argument('--scenario', choices=SCENARIOS)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if args.prepare_assets:
        print(prepare_assets(args.proto_root))
    if (args.scenario is None) != (args.output is None) or (args.scenario is None and not args.prepare_assets):
        parser.error('give both --scenario and --output, or --prepare-assets')
    if args.scenario is not None:
        world = render_world(args.scenario, args.seed, args.proto_root)
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(world)


if __name__ == '__main__':
    main()
