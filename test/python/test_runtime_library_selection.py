# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import ctypes
import ctypes.util
import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

SOURCE = Path(__file__).resolve().parents[2] / "src/python/py/_dll_directory.py"
SPEC = importlib.util.spec_from_file_location("genai_dll_directory", SOURCE)
LOADER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LOADER)


class RuntimeLibrarySelectionTest(unittest.TestCase):
    def test_explicit_runtime_takes_precedence(self):
        for platform in ("linux", "darwin"):
            with (
                self.subTest(platform=platform),
                mock.patch.object(LOADER.sys, "platform", platform),
                mock.patch.dict(os.environ, {"ORT_LIB_PATH": "/fresh/libonnxruntime.so"}, clear=True),
                mock.patch.object(LOADER.ctypes, "CDLL") as load,
                mock.patch.object(LOADER.importlib.util, "find_spec") as find,
            ):
                self.assertEqual(LOADER.add_onnxruntime_dependency(), "/fresh/libonnxruntime.so")
                load.assert_not_called()
                find.assert_not_called()
                self.assertEqual(os.environ["ORT_LIB_PATH"], "/fresh/libonnxruntime.so")

    def test_empty_explicit_runtime_is_rejected(self):
        with (
            mock.patch.object(LOADER.sys, "platform", "linux"),
            mock.patch.dict(os.environ, {"ORT_LIB_PATH": ""}, clear=True),
            mock.patch.object(LOADER.ctypes, "CDLL") as load,
        ):
            with self.assertRaisesRegex(ImportError, "must not be empty"):
                LOADER.add_onnxruntime_dependency()
            load.assert_not_called()

    def test_unset_override_preserves_installed_package_selection(self):
        with (
            mock.patch.object(LOADER.sys, "platform", "linux"),
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(
                LOADER.importlib.util,
                "find_spec",
                return_value=mock.Mock(submodule_search_locations=["/installed/onnxruntime"]),
            ),
            mock.patch.object(LOADER.glob, "glob", return_value=["/installed/onnxruntime/capi/runtime.so"]),
            mock.patch.object(LOADER.ctypes, "CDLL") as load,
        ):
            self.assertEqual(LOADER.add_onnxruntime_dependency(), "/installed/onnxruntime/capi/runtime.so")
            load.assert_not_called()
            self.assertNotIn("ORT_LIB_PATH", os.environ)


@unittest.skipUnless(
    sys.platform.startswith("linux") and os.environ.get("GENAI_TEST_NATIVE_IMPORT") == "1",
    "requires the installed Linux wheels",
)
class NativeRuntimeImportTest(unittest.TestCase):
    def run_import(self, script, path=None):
        env = os.environ.copy()
        env.pop("ORT_LIB_PATH", None)
        if path is not None:
            env["ORT_LIB_PATH"] = path
        result = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}")

    def test_discovered_runtime_does_not_set_override(self):
        self.run_import(
            """
import os
import numpy as np
import onnxruntime_genai as genai

assert "ORT_LIB_PATH" not in os.environ
assert genai.Tensor(np.zeros(1, dtype=np.float32)).as_numpy().shape == (1,)
"""
        )

    def test_incompatible_or_missing_override_raises_import_error(self):
        incompatible = ctypes.util.find_library("m")
        self.assertIsNotNone(incompatible, "libm is required for the incompatible library test")
        ctypes.CDLL(incompatible)

        for path, error in (
            (incompatible, "OrtGetApiBase"),
            ("/missing/onnxruntime.so", "Could not load the requested ONNX Runtime library"),
        ):
            with self.subTest(path=path):
                self.run_import(
                    f"""
import os

try:
    import onnxruntime_genai
except ImportError as exc:
    assert {error!r} in str(exc), str(exc)
    assert {path!r} in str(exc), str(exc)
    assert os.environ["ORT_LIB_PATH"] == {path!r}
else:
    raise AssertionError("an invalid override must not fall back to the installed runtime")
""",
                    path=path,
                )


if __name__ == "__main__":
    unittest.main()
