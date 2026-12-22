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


class ChooseInstallTests(unittest.TestCase):
    def choose(self, installed, compute, gpu):
        with tempfile.TemporaryDirectory() as folder:
            primary = Path(folder) / "paddle"
            primary.mkdir()
            if installed:
                pb._write_marker(primary, installed, "3.12", compute)
            with patch.object(pb.sys, "platform", "win32"):
                marker = pb._read_marker(primary)
                if marker:
                    marker["platform"] = "win32"
                    (primary / pb.MARKER_NAME).write_text(json.dumps(marker), encoding="utf-8")
                path, variant = pb._choose_install(primary, pb.pick_variant(gpu), "3.12", gpu)
            return path.name, variant

    def test_install_choice(self):
        none = GpuInfo("none", "", None, None, "")
        for installed, compute, gpu, expected in (
                ("cu126", 8.6, nvidia(None), ("paddle", "cu126")),
                ("cu126", 8.6, none, ("paddle", "cu126")),
                ("cu126", None, nvidia(None), ("paddle-cpu", "cpu")),
                ("cu126", 12.0, nvidia(None), ("paddle-cpu", "cpu")),
                ("cu126", None, nvidia(12.0), ("paddle-cpu", "cpu")),
                ("cu126", 8.6, nvidia(12.0), ("paddle-cpu", "cpu")),
                ("cpu", 12.0, nvidia(12.0), ("paddle", "cpu")),
                ("cpu", None, nvidia(8.6), ("paddle", "cu126")),
                (None, None, nvidia(12.0), ("paddle-cpu", "cpu")),
                (None, None, none, ("paddle", "cpu")),
                (None, None, nvidia(8.6), ("paddle", "cu126"))):
            with self.subTest(installed=installed, compute=compute, gpu=gpu):
                self.assertEqual(self.choose(installed, compute, gpu), expected)

    def test_failed_probe_keeps_the_recorded_compute(self):
        with tempfile.TemporaryDirectory() as folder:
            pkg = Path(folder)
            (pkg / "paddle").mkdir()
            pb._write_marker(pkg, "cu126", "3.12", 8.6)
            with patch.object(pb, "_install_wheels"):
                pb._install_if_needed(pkg, "cu126", "3.12", nvidia(None))
            self.assertEqual(pb._read_marker(pkg)["compute"], 8.6)

    def test_ensure_paddle_activates_the_chosen_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            primary = Path(folder) / "paddle"
            with patch.object(pb, "_pkg_dir", return_value=primary), \
                    patch.object(pb, "detect_gpu", return_value=nvidia(12.0)), \
                    patch.object(pb, "_site_paddle_ok", return_value=False), \
                    patch.object(pb, "_install_wheels"), \
                    patch.object(pb, "_prepare_pdx_cache_home"), \
                    patch.object(pb, "_activate") as activate, \
                    patch.object(pb, "_verify") as verify:
                pb.ensure_paddle()
            activate.assert_called_once_with(primary.with_name("paddle-cpu"))
            verify.assert_called_once_with("cpu")
            self.assertTrue((primary.with_name("paddle-cpu") / pb.MARKER_NAME).is_file())


if __name__ == "__main__":
    unittest.main()
