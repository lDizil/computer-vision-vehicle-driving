import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import preflight_carla_0915 as p


class PreflightTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.route_path = Path(work.name) / 'fixture.xml'
        points = ''.join(f'<position x="{118.025*i/59}" y="0" z="{1.6*i/59}"/>' for i in range(60))
        raw = ('<routes><route id="3255" town="Town13"><waypoints>' + points +
               '</waypoints><scenarios><scenario type="ParkingCrossingPedestrian"/>'
               '</scenarios></route></routes>').encode()
        self.route_path.write_bytes(raw)
        fixture_pin = patch.object(p,'ROUTE_SHA256',hashlib.sha256(raw).hexdigest())
        fixture_pin.start()
        self.addCleanup(fixture_pin.stop)

    def test_pinned_route_is_parsed_and_measured(self):
        value = p.inspect_route(self.route_path)
        self.assertEqual(value['town'], 'Town13')
        self.assertEqual(value['scenario'], 'ParkingCrossingPedestrian')
        self.assertEqual(value['waypoint_count'], 60)
        self.assertEqual(value['rise_m'], 1.6)
        self.assertAlmostEqual(value['length_xy_m'], 118.025)

    def test_altered_xml_not_a_substitute_even_if_wellformed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'other.xml'
            path.write_bytes(self.route_path.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'frozen'):
                p.inspect_route(path)

    def test_detects_invalid_server_artifact_and_only_reports_elf_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(p.check_package(root), 'missing_server_launcher')
            (root / 'CarlaUE4.sh').touch()
            self.assertEqual(p.check_package(root), 'missing_server_binary')
            binary = root / p._SERVER_BIN
            binary.parent.mkdir(parents=True)
            binary.write_bytes(b'\x7fELF\x02\x01' + bytes(12) + b'\xb7\x00')  # AArch64.
            self.assertEqual(p.check_package(root), 'wrong_binary_architecture')
            binary.write_bytes(b'\x7fELF\x02\x01' + bytes(12) + b'\x3e\x00')
            self.assertEqual(p.check_package(root), 'amd64_linux_elf_only')
            self.assertEqual(p.check_package(root / 'with space'), 'not_an_absolute_shell_safe_carla_root')

    def test_apple_silicon_route_match_not_a_running_simulator(self):
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink), patch.object(p.platform, 'system', return_value='Darwin'), \
                patch.object(p.platform, 'machine', return_value='arm64'):
            ret = p.main(['--routes', str(self.route_path)])
        self.assertEqual(ret, 2)
        value = json.loads(sink.getvalue())
        self.assertIn('stock_linux_amd64_server_not_native_on_this_host', value['blockers'])
        self.assertEqual(value['route']['id'], '3255')
        self.assertEqual(value['vulkan_rendering'], 'not_measured')
        self.assertNotIn('rpc', value)

    def test_read_only_live_metadata_is_never_an_rgb_result(self):
        settings = SimpleNamespace(no_rendering_mode=False, synchronous_mode=True, fixed_delta_seconds=.05)
        world = SimpleNamespace(get_map=lambda: SimpleNamespace(name='/Game/Carla/Maps/Town13'),
                                get_settings=lambda: settings)
        client = SimpleNamespace(get_client_version=lambda: '0.9.15', get_server_version=lambda: '0.9.15',
                                 get_available_maps=lambda: ['/Game/Carla/Maps/Town13'], get_world=lambda: world)
        out = p.inspect_live(client)
        self.assertEqual(out['status'], 'metadata_matches')
        self.assertEqual(out['rgb_output'], 'not_measured')
        settings.no_rendering_mode = True
        self.assertEqual(p.inspect_live(client)['status'], 'no_rendering_camera_output_invalid')

    def test_version_or_wrong_map_stops_before_reading_world(self):
        old = SimpleNamespace(get_client_version=lambda: '0.9.14', get_server_version=lambda: '0.9.15')
        self.assertEqual(p.inspect_live(old)['status'], 'version_mismatch')
        off = SimpleNamespace(get_client_version=lambda: '0.9.15', get_server_version=lambda: '0.9.15',
                              get_available_maps=lambda: ['/Game/Carla/Maps/Town13_Opt'])
        self.assertEqual(p.inspect_live(off)['status'], 'town_missing')


if __name__ == '__main__':
    unittest.main()
