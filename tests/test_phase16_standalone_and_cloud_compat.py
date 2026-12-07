"""Phase 16 regression tests: standalone single-repo git clone, ONNX fallback, ComfyUI Registry compliance, and cloud safety."""

from __future__ import annotations

import importlib.util
import inspect
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PKG_NAME = "sv_p16_pkg"
if PKG_NAME not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        PKG_NAME, os.path.join(REPO_ROOT, "__init__.py"), submodule_search_locations=[REPO_ROOT]
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[PKG_NAME] = mod
    spec.loader.exec_module(mod)

sv_pkg = sys.modules[PKG_NAME]
seam_repair_bridge = importlib.import_module(f"{PKG_NAME}.core.seam_repair_bridge")
rife_micro_bridge = importlib.import_module(f"{PKG_NAME}.core.rife_micro_bridge")
fuzzpuppy_engine = importlib.import_module(f"{PKG_NAME}.seam_bridge.fuzzpuppy_engine")
server_routes = importlib.import_module(f"{PKG_NAME}.server_routes")


class TestPhase16StandaloneAndCloudCompat(unittest.TestCase):
    def test_10_nodes_registered_and_no_dead_web_dir_in_subpkg(self):
        self.assertEqual(len(sv_pkg.NODE_CLASS_MAPPINGS), 10)
        self.assertIn("AchengSeamBridge", sv_pkg.NODE_CLASS_MAPPINGS)
        self.assertIn("AchengFuzzPuppyClipMerge", sv_pkg.NODE_CLASS_MAPPINGS)
        sb_init = (Path(REPO_ROOT) / "seam_bridge" / "__init__.py").read_text(encoding="utf-8")
        self.assertNotIn("WEB_DIRECTORY", sb_init)

    def test_seam_repair_bridge_uses_bundled_engine_without_legacy_repo(self):
        old_cache = seam_repair_bridge._FP_ENGINE_MOD
        try:
            seam_repair_bridge._FP_ENGINE_MOD = None
            eng = seam_repair_bridge._load_fuzzpuppy_engine()
            self.assertIs(eng, fuzzpuppy_engine)
            self.assertTrue(callable(getattr(eng, "merge_clips_fuzzpuppy", None)))
            self.assertTrue(callable(getattr(eng, "evaluate_seam_window_qc", None)))
        finally:
            seam_repair_bridge._FP_ENGINE_MOD = old_cache

    def test_rife_micro_bridge_uses_bundled_onnx_when_pth_missing(self):
        fa = torch.rand((1, 64, 96, 3), dtype=torch.float32)
        fb = torch.rand((1, 64, 96, 3), dtype=torch.float32)
        with mock.patch.object(rife_micro_bridge, "load_cached_rife", return_value=None):
            out, backend = rife_micro_bridge.synthesize_bridge_frames(fa, fb, num_frames=2)
        self.assertEqual(tuple(out.shape), (2, 64, 96, 3))
        self.assertGreaterEqual(float(out.min().item()), 0.0)
        self.assertLessEqual(float(out.max().item()), 1.0)
        try:
            import onnxruntime  # noqa: F401
            has_ort = True
        except ImportError:
            has_ort = False
        if has_ort and (Path(REPO_ROOT) / "seam_bridge" / "models" / "rife422lite_fp32.onnx").is_file():
            self.assertEqual(backend, "rife_onnx")
        else:
            self.assertEqual(backend, "dis_flow_fallback")

    def test_default_onnx_rife_path_honors_env_and_folder_paths(self):
        with tempfile.TemporaryDirectory() as td:
            env_onnx = Path(td) / "override_rife.onnx"
            env_onnx.write_bytes(b"fake-onnx")
            with mock.patch.dict(os.environ, {"SHOTVAULT_RIFE_ONNX_PATH": str(env_onnx)}):
                self.assertEqual(fuzzpuppy_engine.default_onnx_rife_path(), env_onnx)

            # Without env override and when bundled _MODEL_DIR does not have the file, folder_paths.models_dir wins
            cloud_models = Path(td) / "cloud_models"
            cloud_rife = cloud_models / "rife" / "rife422lite_fp32.onnx"
            cloud_rife.parent.mkdir(parents=True, exist_ok=True)
            cloud_rife.write_bytes(b"cloud-onnx")

            fake_fp = types.ModuleType("folder_paths")
            fake_fp.models_dir = str(cloud_models)
            fake_fp.get_folder_paths = lambda k: []
            with (
                mock.patch.dict(os.environ, {"SHOTVAULT_RIFE_ONNX_PATH": ""}),
                mock.patch.object(fuzzpuppy_engine, "_MODEL_DIR", Path(td) / "empty_models"),
                mock.patch.dict(sys.modules, {"folder_paths": fake_fp}),
            ):
                self.assertEqual(fuzzpuppy_engine.default_onnx_rife_path(), cloud_rife)

    def test_repair_seam_route_is_nonblocking_and_locked(self):
        self.assertTrue(callable(getattr(server_routes, "handle_repair_seam_request", None)))
        src_handler = inspect.getsource(server_routes.handle_repair_seam_request)
        self.assertIn("_get_assemble_lock", src_handler)
        src_routes = inspect.getsource(server_routes.register_routes)
        self.assertIn("asyncio.to_thread(handle_repair_seam_request", src_routes)

    def test_requirements_and_pyproject_compliance(self):
        req_lines = [
            line.strip()
            for line in (Path(REPO_ROOT) / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        # Must NOT pin/list torch in requirements.txt (ComfyUI standard rule)
        self.assertFalse(any(re.match(r"^torch\b", l, re.I) for l in req_lines), f"torch must not be in requirements.txt: {req_lines}")
        self.assertTrue(any(l.startswith("imageio-ffmpeg") for l in req_lines))

        pyproj = (Path(REPO_ROOT) / "pyproject.toml").read_text(encoding="utf-8")
        m_name = re.search(r'^\s*name\s*=\s*"([^"]+)"', pyproj, re.MULTILINE)
        self.assertIsNotNone(m_name)
        assert m_name is not None
        self.assertNotIn("comfyui", m_name.group(1).lower())
        self.assertIn("dependencies = [", pyproj)
        self.assertIn("imageio-ffmpeg", pyproj)
        self.assertNotRegex(pyproj, r'"torch[><=!]')

    def test_auto_queue_env_killswitch(self):
        with mock.patch.dict(os.environ, {"SHOTVAULT_DISABLE_AUTO_QUEUE": "1"}):
            self.assertFalse(server_routes.schedule_next_queue_head([2, 3]))


if __name__ == "__main__":
    unittest.main()
