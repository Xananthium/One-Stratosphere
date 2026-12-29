"""Local component resolution without an installer, GPU or running server."""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_control import engine_component as engines


class LocalComponents(unittest.TestCase):
    def test_backend_uses_explicit_override_or_hardware(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(engines, "host_platform", return_value="macos-arm64"):
            settings = Path(tmp) / "settings.json"
            settings.write_text('{"engine_backend": "cuda"}', encoding="utf-8")
            env = {"STRATA_SETTINGS_FILE": str(settings)}
            self.assertEqual(engines.detect_backend(env), ("metal", "platform"))
            env["STRATA_ENGINE_BACKEND"] = "nvidia"
            self.assertEqual(engines.detect_backend(env), ("cuda", "environment"))

    @mock.patch.object(engines, "host_platform", return_value="linux-x86_64")
    @mock.patch.dict(os.environ, STRATA_ENGINE_BACKEND="cuda", STRATA_REQUIRE_SIGNED_COMPONENTS="")
    def test_shape_respects_config_backend_and_checks_local_files(self, _platform):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "shapes/q4_lite/engine/local"
            folder.mkdir(parents=True)
            exe = folder / "test-engine"
            exe.write_bytes(b"test")
            exe.chmod(0o700)
            manifest = {
                "schema_version": 1, "id": "strata-q4-lite", "shape": "q4_lite",
                "platform": "linux-x86_64", "backend": "cpu", "version": "1",
                "entrypoint": exe.name,
                "files": [{"path": exe.name, "bytes": 4, "sha256": hashlib.sha256(b"test").hexdigest()}],
            }
            (folder / engines.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
            ref, config = "component:strata-q4-lite", {"backend": "cpu"}
            self.assertEqual(engines.expand(ref, config, root=root), str(exe))
            exe.write_bytes(b"edit")
            with self.assertRaisesRegex(engines.EngineIntegrityError, "SHA-256"):
                engines.expand(ref, config, root=root)
