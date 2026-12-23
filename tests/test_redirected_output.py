import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TITLE = "MARVEL T\u014dkon: Fighting Souls"

LAUNCH = """
import runpy, sys, types
from unittest.mock import MagicMock

sys.path[:0] = [{work!r}, {root!r}]
import websockets
websockets.serve = MagicMock()
sys.modules["paddleocr"] = MagicMock()
sys.modules["required_config"] = types.SimpleNamespace(REQUIRED_CONFIG=[])
import core
for name in ("paddle_bootstrap", "broadcast", "dialog", "update"):
    stub = MagicMock()
    sys.modules["core." + name] = stub
    setattr(core, name, stub)
import pygetwindow
polls = []

def windows(title):
    polls.append(title)
    if len(polls) == 3:
        raise SystemExit(0)
    return []

pygetwindow.getWindowsWithTitle = windows
runpy.run_module("core.core", run_name="__main__", alter_sys=True)
"""


def test_window_title_missing_from_the_output_encoding(tmp_path):
    (tmp_path / "routines.py").write_text(
        'client_name = "stub"\npayload = {"state": None}\nstates_to_functions = {None: []}\n',
        encoding="utf-8")
    (tmp_path / "config.ini").write_text(
        "[settings]\nserver_port = 6565\ncapture_mode = game\nrefresh_rate = 0.01\n"
        f"executable_title = {TITLE}\n", encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-B", "-c", LAUNCH.format(work=str(tmp_path), root=str(ROOT))],
        cwd=tmp_path, capture_output=True, timeout=40,
        env={**os.environ, "PYTHONIOENCODING": "cp1252"})
    output = (done.stdout + done.stderr).decode("cp1252")
    logs = "".join(p.read_text(encoding="utf-8") for p in tmp_path.glob("logs/*.log"))
    assert "UnicodeEncodeError" not in output + logs
    assert "Executable MARVEL T?kon: Fighting Souls not found" in output
    assert logs.count(TITLE) == 1
