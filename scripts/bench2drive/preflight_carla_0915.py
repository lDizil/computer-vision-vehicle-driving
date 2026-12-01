"""Read-only preflight for Bench2Drive 0.0.4 Dev10 route 3255; never starts CARLA."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import sys
import xml.etree.ElementTree as ET


ROUTE_SHA256 = '6dc398c3835578f026d6268c9a8db4bcabf2113a2f9a141611b66fe48bc68327'
ROUTE_ID = '3255'
TOWN = 'Town13'
SCENARIO = 'ParkingCrossingPedestrian'
VERSION = '0.9.15'
_ROUTE_SIZE_LIMIT = 64 * 1024
_SERVER_BIN = Path('CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping')


def inspect_route(path):
    with path.open('rb') as handle:
        blob = handle.read(_ROUTE_SIZE_LIMIT + 1)
    pin = hashlib.sha256(blob).hexdigest()
    if len(blob) > _ROUTE_SIZE_LIMIT or pin != ROUTE_SHA256:
        raise ValueError('The route XML differs from the frozen Dev10 0.0.4 file')
    route, = ET.fromstring(blob).findall('./route[@id="' + ROUTE_ID + '"]')
    scenario, = route.findall('./scenarios/scenario')
    if route.get('town') != TOWN or scenario.get('type') != SCENARIO:
        raise ValueError('The required Town13 pedestrian crossing is absent')
    waypoints = [tuple(float(w.get(k)) for k in ('x', 'y', 'z')) for w in route.findall('./waypoints/position')]
    horizontal = sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(waypoints, waypoints[1:]))
    rise = waypoints[-1][2] - waypoints[0][2]
    return {'sha256': pin, 'id': ROUTE_ID, 'town': TOWN, 'scenario': SCENARIO, 'waypoint_count': len(waypoints),
            'length_xy_m': round(horizontal, 3), 'rise_m': round(rise, 3), 'grade_average_pct': round(100 * rise / horizontal, 3)}


def check_package(carla_root):
    # B2D constructs a shell command from CARLA_ROOT without quoting it.
    if carla_root is None:
        return 'not_provided'
    if not carla_root.is_absolute() or re.fullmatch(r'[\w./-]+', str(carla_root)) is None:
        return 'not_an_absolute_shell_safe_carla_root'
    if not (carla_root / 'CarlaUE4.sh').is_file():
        return 'missing_server_launcher'
    server = carla_root / _SERVER_BIN
    if not server.is_file():
        return 'missing_server_binary'
    with server.open('rb') as handle:
        head = handle.read(20)
    if not (len(head) == 20 and head.startswith(b'\x7fELF\x02\x01') and head[18:20] == b'\x3e\x00'):
        return 'wrong_binary_architecture'
    return 'amd64_linux_elf_only'


def inspect_live(client):
    """Does not load or tick a map, spawn actors, or change settings."""
    client_version, server_version = client.get_client_version(), client.get_server_version()
    if (client_version, server_version) != (VERSION, VERSION):
        return {'client_version': client_version, 'server_version': server_version, 'status': 'version_mismatch'}
    if TOWN not in {name.rsplit('/', 1)[-1] for name in client.get_available_maps()}:
        return {'client_version': client_version, 'server_version': server_version, 'status': 'town_missing'}
    world = client.get_world()
    current_town = world.get_map().name.rsplit('/', 1)[-1]
    settings = world.get_settings()
    status = 'metadata_matches'
    if settings.no_rendering_mode:
        status = 'no_rendering_camera_output_invalid'
    elif current_town != TOWN:
        status = 'town_installed_but_not_loaded'
    return {'client_version': client_version, 'server_version': server_version, 'status': status,
            'current_town': current_town, 'world_synchronous': settings.synchronous_mode,
            'world_fixed_delta_s': settings.fixed_delta_seconds, 'rgb_output': 'not_measured'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--routes', required=True, type=Path, help='unmodified Dev10 XML from Bench2Drive 0.0.4')
    parser.add_argument('--carla-root', type=Path, help='unpacked official Linux package')
    parser.add_argument('--rpc-port', type=int, help='optional read-only probe of a caller-owned server on 127.0.0.1')
    args = parser.parse_args(argv)
    if args.rpc_port is not None and not 1 <= args.rpc_port <= 65535:
        parser.error('Invalid loopback CARLA RPC port')
    os_name, architecture = platform.system(), platform.machine()
    py = sys.version_info[:2]
    local_b2d_abi = os_name == 'Linux' and architecture in ('x86_64', 'amd64')
    # Pinned B2D route_parser.py calls Element.getchildren(), removed in Py3.9.
    evaluator_python = py in ((3, 7), (3, 8))
    brief = {'schema': 'mv-bench2drive-route-preflight-v1', 'scope': 'read-only metadata; no route or RGB test',
             'platform': [os_name, architecture], 'python': '.'.join(map(str, py)),
             'local_stock_b2d_platform': local_b2d_abi, 'known_evaluator_py_minor': evaluator_python,
             'vulkan_rendering': 'not_measured', 'camera_calibration': 'not_measured', 'worker_factory': 'not_measured'}
    errors = []
    try:
        brief['route'] = inspect_route(args.routes)
    except (OSError, ValueError, ET.ParseError):
        errors.append('pinned_route_xml_missing_or_mismatch')
    if not local_b2d_abi:
        errors.append('stock_linux_amd64_server_not_native_on_this_host')
    if not evaluator_python:
        errors.append('use_python_3_7_or_3_8_for_unchanged_evaluator')
    try:
        brief['package'] = check_package(args.carla_root)
    except OSError:
        brief['package'] = 'unreadable'
    if brief['package'] != 'amd64_linux_elf_only':
        errors.append('stock_linux_amd64_server_binary_not_found')
    if args.rpc_port is not None and 'route' in brief:
        try:
            import carla

            client = carla.Client('127.0.0.1', args.rpc_port)
            client.set_timeout(2.0)
            brief['rpc'] = inspect_live(client)
            if brief['rpc']['status'] != 'metadata_matches':
                errors.append('live_metadata_does_not_match_pinned_world')
        except (ImportError, RuntimeError, OSError):
            errors.append('local_carla_client_unavailable_or_rpc_failed')
    brief['blockers'] = errors
    print(json.dumps(brief, indent=2, sort_keys=True))
    return 2 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
