"""One Stratosphere starts the server by path so it works from any directory.

    python -m pytest serve/test_server_script_mode.py

The 0.2.16 file split put its re-export block above the file's own `sys.path.insert(0, str(ROOT))` line, so a script start ended with
"ModuleNotFoundError: No module named 'serve'" while every module-mode test passed. These tests start the file by path from a folder that is
not the Terminal's, with no PYTHONPATH, and talk to a mock engine.
"""
from __future__ import annotations

import http.client
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

SERVER = Path(__file__).resolve().parent / "server.py"


def clean_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k.upper() not in ("PYTHONPATH", "PYTHONHOME")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


class ScriptMode(unittest.TestCase):
    def test_help_runs_from_a_foreign_folder(self):
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, str(SERVER), "--help"], cwd=d, env=clean_env(), capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        self.assertIn("usage:", r.stdout)
        self.assertNotIn("ModuleNotFoundError", r.stderr)

    def test_the_server_starts_as_a_script_and_answers(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.Popen([sys.executable, str(SERVER), "--engine", "mock", "--host", "127.0.0.1", "--port", str(port)], cwd=d, env=clean_env(),
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            try:
                status = None
                t0 = time.time()
                while time.time() - t0 < 45 and status is None:
                    if p.poll() is not None:
                        self.fail("the server exited with %s: %s" % (p.returncode, (p.stdout.read() or "")[-800:]))
                    try:
                        c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                        c.request("GET", "/health")
                        status = c.getresponse().status
                        c.close()
                    except OSError:
                        time.sleep(0.3)
                self.assertEqual(status, 200)
            finally:
                p.terminate()
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=15)
                if p.stdout:
                    p.stdout.close()


class PublicLauncher(unittest.TestCase):
    def setUp(self):
        # A clean installation with no user profile, even if this checkout already has models.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        root = self.home / "install"
        root.mkdir()
        self.launcher = shutil.copyfile(SERVER.parents[2] / "one-stratosphere", root / "one-stratosphere")
        (root / "terminal").symlink_to(SERVER.parents[1], target_is_directory=True)

    def launch(self, *args):
        env = dict(clean_env(), HOME=str(self.home), XDG_STATE_HOME=str(self.home),
                   STRATA_RUNTIME_DIR=str(self.home / "runtime"))
        return subprocess.run([sys.executable, str(self.launcher), "serve", *args], cwd=self.home, env=env,
                              capture_output=True, text=True, timeout=15)

    def test_help_from_another_directory(self):
        run = self.launch("--help")
        self.assertEqual(run.returncode, 0, run.stderr[-800:])
        self.assertFalse((self.home / "runtime").exists())
        self.assertFalse((self.home / "one-stratosphere").exists())
        for public in ("One Stratosphere", "one-stratosphere serve", "--parallel", "--batch-groups", "--config", "models/iq3_s/server.json"):
            self.assertIn(public, run.stdout)
        for internal in ("--engine", "--script", "--owner-fd", "mock", "Desktop", "Strata "):
            self.assertNotIn(internal, run.stdout)

    def test_conflicting_context_limits_fail_before_loading_a_profile(self):
        run = self.launch("--fit-max-tokens", "--no-fit-max-tokens")
        self.assertEqual(run.returncode, 2)
        self.assertIn("--fit-max-tokens", run.stderr)
        self.assertIn("--no-fit-max-tokens", run.stderr)

    def test_missing_default_points_to_prepare_and_config(self):
        run = self.launch()
        self.assertEqual(run.returncode, 2)
        self.assertIn("models/iq3_s/server.json", run.stderr)
        self.assertIn("one-stratosphere prepare --model", run.stderr)
        self.assertIn("--config FILE", run.stderr)
        self.assertNotIn("Traceback", run.stderr)

    def test_custom_config_errors(self):
        profile = self.home / "chosen.json"
        for data, message in ((None, "Cannot read"), (b"\xff", "UTF-8"), (b"[]", "JSON object"), (b"{", "line 1, column 2")):
            with self.subTest(message=message):
                if data is not None:
                    profile.write_bytes(data)
                run = self.launch("--config=chosen.json")
                self.assertEqual(run.returncode, 2)
                self.assertIn("chosen.json", run.stderr)
                self.assertIn(message, run.stderr)
                self.assertNotIn("Traceback", run.stderr)
                self.assertNotIn("[strata]", run.stderr)

    def test_public_command_cannot_select_a_test_engine(self):
        for args in (["--engine", "mock"], ["--engine=mock"], ["--engine", "other"]):
            run = self.launch(*args)
            self.assertEqual(run.returncode, 2)
            self.assertIn("Remove --engine", run.stderr)


if __name__ == "__main__":
    unittest.main()
