"""Read-only Linux/Vulkan screen before installing CARLA; never opens a simulator."""

import argparse
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys


_DEVICE = re.compile(r"^\s*GPU[0-9]+\s*:\s*$")
_DEVICE_FIELDS = {"deviceName", "deviceType", "apiVersion", "driverID", "driverName", "driverInfo"}
_HARDWARE_TYPES = {"PHYSICAL_DEVICE_TYPE_DISCRETE_GPU", "PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU"}
_SOFTWARE = re.compile(r"lavapipe|llvmpipe|swiftshader|software rasterizer", re.IGNORECASE)


def vulkan_devices(summary):
    devices = []
    for line in summary.splitlines():
        if _DEVICE.fullmatch(line):
            devices.append({})
            continue
        key, sep, value = line.partition("=")
        if devices and sep and key.strip() in _DEVICE_FIELDS:
            devices[-1][key.strip()] = value.strip()
    for device in devices:
        software = (device.get("deviceType") == "PHYSICAL_DEVICE_TYPE_CPU" or
                    bool(_SOFTWARE.search(" ".join(device.values()))))
        kind = device.get("deviceType")
        version = device.get("apiVersion", "")
        legacy = re.fullmatch(r"\d+ \((\d+\.\d+\.\d+)\)", version)
        version_match = re.fullmatch(r"(\d+)\.(\d+)\.\d+", legacy[1] if legacy else version)
        if software:
            device["classification"] = "software"
        elif kind in _HARDWARE_TYPES and version_match and tuple(map(int, version_match.groups())) >= (1, 1):
            device["classification"] = "hardware_candidate"
        else:
            device["classification"] = "unverified"
    return devices


def inspect_host(system, machine, userspace_bits, render_nodes, summary=None, *, vk_status="not_measured"):
    native_abi = system == "Linux" and machine in {"x86_64", "amd64"} and userspace_bits == 64
    devices = vulkan_devices(summary) if summary is not None else []
    candidates = [device for device in devices if device["classification"] == "hardware_candidate"]
    blockers = []
    if not native_abi:
        blockers.append("linux_amd64_abi_not_observed")
    if not candidates:
        blockers.append("hardware_vulkan_device_not_detected")
    return {"schema": "mv-bench2drive-host-screen-v1", "platform": [system, machine], "userspace_bits": userspace_bits,
            "linux_amd64_abi_observed": native_abi, "dri_render_nodes": list(render_nodes),
            "vulkan_probe": vk_status, "vulkan_devices": devices,
            "status": "blocked" if blockers else "candidate_only", "blockers": blockers,
            "carla_rendering": "not_measured", "additional_maps": "not_measured", "vram": "not_measured"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--capture", type=Path, help="optional new JSON path for the report and raw vulkaninfo output")
    args = parser.parse_args(argv)
    system, machine = platform.system(), platform.machine()
    tool = shutil.which("vulkaninfo") if system == "Linux" else None
    status = "vulkaninfo_unavailable" if system == "Linux" else "requires_linux_guest_or_host"
    summary, raw, stderr = None, None, None
    if tool is not None:
        try:
            result = subprocess.run((tool, "--summary"), capture_output=True, text=True, timeout=12, check=False)
            raw, stderr = result.stdout, result.stderr
            if result.returncode == 0:
                summary, status = raw, "enumeration_completed"
            else:
                status = f"enumeration_failed_exit_{result.returncode}"
        except subprocess.TimeoutExpired:
            status = "enumeration_timed_out"
        except OSError:
            status = "enumeration_failed_to_start"
    nodes = sorted(path.name for path in Path("/dev/dri").glob("renderD*")) if system == "Linux" else []
    brief = inspect_host(system, machine, 64 if sys.maxsize > 2**32 else 32, nodes, summary, vk_status=status)
    if args.capture is not None:
        with args.capture.open("x", encoding="utf-8") as handle:
            json.dump({**brief, "vulkan_stdout": raw, "vulkan_stderr": stderr}, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    print(json.dumps(brief, indent=2, ensure_ascii=False))
    return 2 if brief["blockers"] else 0


if __name__ == "__main__":
    sys.exit(main())
