import unittest

from study.host_probe import inspect_host, vulkan_devices


SUMMARY = """
Devices:
========
GPU0:
    apiVersion = 1.3.289
    deviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
    deviceName = NVIDIA RTX A4000
    driverName = NVIDIA
GPU1:
    apiVersion = 1.3.211
    deviceType = PHYSICAL_DEVICE_TYPE_CPU
    deviceName = llvmpipe (LLVM 20.1.5, 256 bits)
    driverName = llvmpipe
"""


class HostProbeTest(unittest.TestCase):
    def test_driver_listing_never_claims_carla_rendering(self):
        result = inspect_host("Linux", "x86_64", 64, ["renderD128"], SUMMARY)
        self.assertEqual(result["status"], "candidate_only")
        self.assertEqual(result["blockers"], [])
        self.assertEqual(result["carla_rendering"], "not_measured")
        self.assertEqual(result["vram"], "not_measured")
        self.assertEqual([device["classification"] for device in result["vulkan_devices"]],
                         ["hardware_candidate", "software"])

    def test_legacy_vulkaninfo_output_does_not_hide_discrete_hardware(self):
        legacy = SUMMARY.replace("apiVersion = 1.3.289", "apiVersion = 4206834 (1.3.242)")
        self.assertEqual(inspect_host("Linux", "x86_64", 64, [], legacy)["status"], "candidate_only")
        for invalid in ("4206834 (1.0.50)", "1.3.242)", "4206834 (1.3.242"):
            with self.subTest(version=invalid):
                output = legacy.replace("4206834 (1.3.242)", invalid)
                self.assertEqual(inspect_host("Linux", "x86_64", 64, [], output)["status"], "blocked")

    def test_arm_vm_or_mac_host_never_pass_even_with_vulkan_report(self):
        for system, machine in (("Darwin", "arm64"), ("Linux", "aarch64")):
            with self.subTest(system=system):
                result = inspect_host(system, machine, 64, [], SUMMARY)
                self.assertEqual(result["blockers"], ["linux_amd64_abi_not_observed"])

    def test_software_and_virtual_only_are_not_hardware_evidence(self):
        demo = """
GPU0:
    apiVersion = 1.3.289
    deviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
    driverName = SwiftShader
GPU1:
    apiVersion = 1.3.289
    deviceType = PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU
    driverName = Venus
"""
        self.assertEqual([device["classification"] for device in vulkan_devices(demo)], ["software", "unverified"])
        result = inspect_host("Linux", "amd64", 64, ["renderD128"], demo)
        self.assertEqual(result["blockers"], ["hardware_vulkan_device_not_detected"])

    def test_absence_or_unqualified_api_remains_blocked(self):
        absent = inspect_host("Linux", "aarch64", 64, [], vk_status="vulkaninfo_unavailable")
        self.assertEqual(len(absent["blockers"]), 2)
        self.assertEqual(absent["vulkan_devices"], [])
        old_driver = vulkan_devices(SUMMARY.replace("1.3.289", "1.0.50"))
        self.assertEqual(old_driver[0]["classification"], "unverified")


if __name__ == "__main__":
    unittest.main()
