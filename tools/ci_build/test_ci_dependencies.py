# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Checks that GitHub Actions CI stays free of Azure credentials, Blob Storage and ACR, and tests the local actions.

Run from the repository root: python -m unittest discover -s tools/ci_build -p "test_ci_dependencies.py"
"""

import hashlib
import json
import os
import re
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
ACTIONS_DIR = REPO_ROOT / ".github" / "actions"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ACTIONS_DIR))
sys.path.insert(0, str(ACTIONS_DIR / "format-lint-check"))

import format_lint_check  # noqa: E402
import resolve_docker_base_image as resolver  # noqa: E402
import tool_cache  # noqa: E402

FORBIDDEN_PATTERNS = {
    "Azure CLI login": r"\baz\s+(login|acr)\b",
    "azcopy": r"(?i)\bazcopy",
    "Azure Blob Storage": r"(?i)\.blob\.core\.windows\.net",
    "Azure Container Registry": r"(?i)\.azurecr\.io",
    "OIDC token permission": r"\bid-token\s*:",
    "azure/login action": r"\bazure/login\b",
    "package publishing permission": r"\bpackages\s*:\s*write\b",
    "Terrapin": r"(?i)terrapin",
    "external onnxruntime-github-actions": r"\buses\s*:\s*['\"]?microsoft/onnxruntime-github-actions/",
}

# Temporary exception: the CUDA 12.8 Blob Storage download stays until the SDK is verified in these runner images.
# Each entry is an exact (workflow, stripped line) pair, so any other Azure use still fails.
CUDA_DOWNLOAD_EXCEPTION_LINES = {
    "AZCOPY_AUTO_LOGIN_TYPE: MSI",
    "AZCOPY_MSI_CLIENT_ID: d712a4c7-a0cf-4e87-af75-31510eba0a8e",
    (
        'azcopy.exe cp --recursive "https://lotusscus.blob.core.windows.net/models/cuda_sdk/v${{ env.cuda_version }}" '
        "${{ env.cuda_dir}}"
    ),
}
ALLOWED_LINES = {
    (f".github/workflows/{workflow}", line)
    for workflow in ("win-cuda-x64-build.yml", "win-winml-x64-build.yml")
    for line in CUDA_DOWNLOAD_EXCEPTION_LINES
}


def github_files():
    return sorted(p for p in (REPO_ROOT / ".github").rglob("*") if p.suffix in (".yml", ".yaml", ".py") and p.is_file())


class GitHubActionsDependencyTest(unittest.TestCase):
    def test_no_forbidden_azure_dependencies(self):
        violations = []
        for path in github_files():
            relative = path.relative_to(REPO_ROOT).as_posix()
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if (relative, line.strip()) in ALLOWED_LINES:
                    continue
                violations.extend(
                    f"{relative}:{number}: {name}: {line.strip()}"
                    for name, pattern in FORBIDDEN_PATTERNS.items()
                    if re.search(pattern, line)
                )
        self.assertEqual(violations, [])

    def test_local_actions_exist(self):
        uses = re.compile(r"\buses\s*:\s*['\"]?\./(\.github/actions/[\w.-]+)")
        for path in (REPO_ROOT / ".github" / "workflows").glob("*.yml"):
            for action in uses.findall(path.read_text(encoding="utf-8")):
                self.assertTrue((REPO_ROOT / action / "action.yml").is_file(), f"{path.name} uses missing {action}")


class ResolverTest(unittest.TestCase):
    def write_manifest(self, repository):
        manifest = json.loads(resolver.MANIFEST_PATH.read_text(encoding="utf-8"))
        next(iter(manifest["images"].values()))["repository"] = repository
        path = Path(self.temp_dir.name) / "base-images.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return mock.patch.object(resolver, "MANIFEST_PATH", path)

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_every_family_resolves_to_public_ghcr(self):
        manifest = resolver.load_manifest()
        for family in manifest["images"]:
            self.assertRegex(
                resolver.resolve_family(family, manifest),
                r"^ghcr\.io/microsoft/onnxruntime/base/[a-z0-9_]+@sha256:[0-9a-f]{64}$",
            )

    def test_dockerfile_default_adds_ghcr_base_image(self):
        dockerfile = resolver.DOCKER_DIR / "manylinux" / "Dockerfile.manylinux2_28_cuda_12.8"
        args = resolver.resolve_build_args(str(dockerfile), "--build-arg BUILD_UID=1001")
        self.assertEqual(args[:3], ["--build-arg", "BUILD_UID=1001", "--build-arg"])
        self.assertTrue(args[3].startswith("BASEIMAGE=ghcr.io/microsoft/onnxruntime/base/cuda12_x64_almalinux8_gcc14@"))

    def test_explicit_base_image_is_preserved(self):
        args = resolver.resolve_build_args("Dockerfile", "--build-arg BASEIMAGE=example/custom:1")
        self.assertEqual(args, ["--build-arg", "BASEIMAGE=example/custom:1"])

    def test_non_ghcr_repository_is_rejected(self):
        for repository in (
            "onnxruntimebuildcache.azurecr.io/internal/azureml/onnxruntime/build/cpu",
            "ghcr.io/other/onnxruntime/base/cpu",
        ):
            with (
                self.subTest(repository=repository),
                self.write_manifest(repository),
                self.assertRaisesRegex(ValueError, "must start with"),
            ):
                resolver.load_manifest()


class ToolCacheTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.archive = root / "tool-1.0.zip"
        with zipfile.ZipFile(self.archive, "w") as zf:
            zf.writestr("tool-1.0/bin/tool.txt", "hello")
        self.sha512 = hashlib.sha512(self.archive.read_bytes()).hexdigest()
        self.url = self.archive.as_uri()
        env = {"RUNNER_TOOL_CACHE": str(root / "cache"), "RUNNER_TEMP": str(root)}
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_verified_archive_is_cached_and_reused(self):
        prepared = []
        tool_dir = tool_cache.cache_tool(
            "tool", "1.0", "x64", self.url, "sha512", self.sha512.upper(), "tool-1.0", prepared.append
        )
        self.assertEqual((tool_dir / "bin" / "tool.txt").read_text(), "hello")
        self.assertTrue((tool_dir.parent / "x64.complete").exists())
        self.assertEqual(len(prepared), 1)
        self.archive.unlink()
        self.assertEqual(
            tool_cache.cache_tool("tool", "1.0", "x64", self.url, "sha512", self.sha512, "tool-1.0"), tool_dir
        )

    def test_hash_mismatch_fails_without_caching(self):
        with self.assertRaisesRegex(SystemExit, "hash mismatch"):
            tool_cache.cache_tool("tool", "1.0", "x64", self.url, "sha512", "0" * 128, "tool-1.0")
        self.assertFalse((Path(os.environ["RUNNER_TOOL_CACHE"]) / "tool" / "1.0" / "x64").exists())

    def test_incomplete_cache_is_replaced(self):
        stale = Path(os.environ["RUNNER_TOOL_CACHE"]) / "tool" / "1.0" / "x64"
        stale.mkdir(parents=True)
        (stale / "partial").write_text("")
        tool_dir = tool_cache.cache_tool("tool", "1.0", "x64", self.url, "sha512", self.sha512, "tool-1.0")
        self.assertFalse((tool_dir / "partial").exists())
        self.assertTrue((tool_dir / "bin" / "tool.txt").exists())


class FormatLintCheckTest(unittest.TestCase):
    def test_find_c_files_skips_hidden_paths_and_other_extensions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("a.c", "src/b.cpp", "src/c.cc", "src/d.h", "src/e.hpp", "src/f.py", ".hidden/g.h", "src/.h.h"):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text("")
            found = {p.relative_to(root).as_posix() for p in format_lint_check.find_c_files(root)}
        self.assertEqual(found, {"a.c", "src/b.cpp", "src/c.cc", "src/d.h", "src/e.hpp"})


if __name__ == "__main__":
    unittest.main()
