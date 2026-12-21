import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import paddle_bootstrap as pb  # noqa: E402
from gpu_detect import GpuInfo  # noqa: E402


def nvidia(compute):
    return GpuInfo("nvidia", "card", (560,), compute, "test")


class PickVariantTests(unittest.TestCase):
    def check(self, platform, expected):
        with patch.object(pb.sys, "platform", platform):
            for compute, variant in expected.items():
                with self.subTest(platform=platform, compute=compute):
                    self.assertEqual(pb.pick_variant(nvidia(compute)), variant)

    def test_windows_uses_gpu_build_only_on_supported_cards(self):
        self.check("win32", {
            5.2: "cpu", 6.1: "cpu", 7.0: "cpu",
            7.5: "cu126", 8.0: "cu126", 8.6: "cu126", 8.9: "cu126",
            12.0: "cpu", None: "cpu",
        })

    def test_linux_only_rules_out_newer_cards(self):
        self.check("linux", {6.1: "cu126", 8.9: "cu126", 12.0: "cpu", None: "cpu"})

    def test_no_nvidia_card_uses_cpu(self):
        self.assertEqual(pb.pick_variant(GpuInfo("none", "", None, None, "")), "cpu")


class MarkerTests(unittest.TestCase):
    def test_gpu_install_is_replaced_when_cpu_is_needed(self):
        with tempfile.TemporaryDirectory() as folder:
            pkg = Path(folder)
            for installed, wanted, keep in (
                    ("cu126", "cpu", False), ("cpu", "cu126", False),
                    ("cpu", "cpu", True), ("cu126", "cu126", True)):
                with self.subTest(installed=installed, wanted=wanted):
                    pb._write_marker(pkg, installed, "3.12")
                    self.assertEqual(json.loads((pkg / pb.MARKER_NAME).read_text())["variant"], installed)
                    self.assertEqual(pb._marker_ok(pkg, wanted, "3.12"), keep)


if __name__ == "__main__":
    unittest.main()
