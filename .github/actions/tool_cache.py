# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Download, verify and cache CI tools for the repository's composite actions.

Tools are cached in the runner tool cache with the @actions/tool-cache layout used by the former
microsoft/onnxruntime-github-actions JavaScript actions, so existing runner caches are reused.
"""

import hashlib
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
import zipfile
from pathlib import Path

IS_WINDOWS = sys.platform == "win32"


def run(*cmd, cwd=None):
    print(f"[command]{' '.join(str(c) for c in cmd)}", flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def append_env_file(name, line):
    with open(os.environ[name], "a", encoding="utf-8") as f:
        f.write(line + "\n")


def add_path(directory):
    print(f"Adding {directory} to PATH.")
    append_env_file("GITHUB_PATH", str(directory))
    os.environ["PATH"] = f"{directory}{os.pathsep}{os.environ['PATH']}"


def long_path(path):
    # Avoid MAX_PATH failures for deep archive entries on Windows.
    path = Path(path).resolve()
    return Path(f"\\\\?\\{path}") if IS_WINDOWS and not str(path).startswith("\\\\?\\") else path


def file_digest(path, algorithm):
    digest = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, algorithm, expected_hash, attempts=3):
    temp_dir = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir())
    target = temp_dir / f"{uuid.uuid4()}_{url.rsplit('/', 1)[-1]}"
    print(f"Downloading {url}")
    for attempt in range(1, attempts + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "onnxruntime-genai-ci"})
            with urllib.request.urlopen(request, timeout=300) as response, open(target, "wb") as f:
                shutil.copyfileobj(response, f)
            break
        except OSError as e:
            target.unlink(missing_ok=True)
            if attempt == attempts:
                raise
            print(f"::warning::Download attempt {attempt} failed: {e}. Retrying...")
            time.sleep(10 * attempt)
    if file_digest(target, algorithm).lower() != expected_hash.strip().lower():
        target.unlink()
        raise SystemExit(f"{algorithm.upper()} hash mismatch for downloaded file from {url}.")
    return target


def extract(archive, destination):
    destination.mkdir(parents=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                extracted = Path(zf.extract(info, long_path(destination)))
                mode = info.external_attr >> 16
                if not IS_WINDOWS and mode and not info.is_dir():
                    extracted.chmod(stat.S_IMODE(mode))
    else:
        run("tar", "-xf", archive, "-C", destination)


def publish_tool(root, tool_dir):
    source, destination = long_path(root), long_path(tool_dir)
    for attempt in range(1, 6):
        try:
            os.replace(source, destination)
            return
        except PermissionError as e:
            # Windows can briefly lock the extracted directory after a tool bootstrap.
            if not IS_WINDOWS or e.winerror not in (5, 32, 33) or attempt == 5:
                raise
            print(f"::warning::Tool cache publish attempt {attempt} failed: {e}. Retrying...")
            time.sleep(attempt)


def cache_tool(tool, version, arch, url, algorithm, expected_hash, root_name, prepare=None):
    """Return the cached tool directory, downloading and verifying the archive on a cache miss."""
    tool_dir = Path(os.environ["RUNNER_TOOL_CACHE"]) / tool / version / arch
    marker = tool_dir.parent / f"{arch}.complete"
    if tool_dir.is_dir() and marker.exists():
        print(f"Found cached {tool} at: {tool_dir}")
        return tool_dir

    archive = download(url, algorithm, expected_hash)
    staging = tool_dir.parent / f".{arch}-{uuid.uuid4().hex[:8]}"
    try:
        extract(archive, staging)
        root = staging / root_name
        if not root.is_dir():
            raise SystemExit(f"Extracted {tool} directory not found: {root}")
        if prepare:
            prepare(root)
        if tool_dir.exists():
            shutil.rmtree(long_path(tool_dir))
        marker.unlink(missing_ok=True)
        publish_tool(root, tool_dir)
        marker.write_text("")
    finally:
        archive.unlink(missing_ok=True)
        if staging.exists():
            shutil.rmtree(long_path(staging), ignore_errors=True)
    print(f"Cached {tool} at: {tool_dir}")
    return tool_dir
