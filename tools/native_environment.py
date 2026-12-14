#!/usr/bin/env python3
"""Create the local VAMPyR environment and print its Python executable."""
from __future__ import annotations

import fcntl
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / ".amdi-native"
RELEASE = "2.10.0-0"
ASSETS = {
    ("Linux", "x86_64"): ("linux-64", "701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd"),
    ("Linux", "aarch64"): ("linux-aarch64", "3bb56786e21b9b24024f599fe9185b4a59dc3f9f59937a42311ee583adbbb23c"),
    ("Darwin", "x86_64"): ("osx-64", "8421462a1ef1df9f7acd114f9e2a24c1332ce4f4e29f44465b4acb44e2755172"),
    ("Darwin", "arm64"): ("osx-arm64", "c547639f5caf742236641c362746abb4a3505774753ecd08fe341643670c4c01"),
}
PROJECTION_CHECK = """
from vampyr import vampyr2d
mra = vampyr2d.MultiResolutionAnalysis(box=[0, 1], order=5, max_depth=8)
project = vampyr2d.ScalingProjector(mra, 0.001)
tree = project(lambda r: 0.25)
assert tree.nEndNodes() > 0
"""


def manager_path():
    for name in ("micromamba", "conda", "mamba"):
        path = shutil.which(name)
        if path is not None:
            return Path(path)
    system, machine = platform.system(), platform.machine()
    if machine in {"aarch64", "arm64"}:
        machine = "arm64" if system == "Darwin" else "aarch64"
    key = (system, machine)
    if key not in ASSETS:
        raise RuntimeError(f"Install conda, mamba or micromamba for {key[0]} {key[1]}.")
    platform_id, expected = ASSETS[key]
    filename = "micromamba-" + platform_id
    program = NATIVE / filename
    if program.is_file() and hashlib.sha256(program.read_bytes()).hexdigest() == expected:
        return program
    url = f"https://github.com/mamba-org/micromamba-releases/releases/download/{RELEASE}/{filename}"
    print(f"Downloading micromamba {RELEASE} for {platform_id}", file=sys.stderr)
    with tempfile.TemporaryDirectory(dir=NATIVE) as temp:
        downloaded = Path(temp) / filename
        with urllib.request.urlopen(url, timeout=90) as response, downloaded.open("wb") as dest:
            shutil.copyfileobj(response, dest)
        if hashlib.sha256(downloaded.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Checksum verification failed for {filename}.")
        downloaded.chmod(0o755)
        downloaded.replace(program)
    return program


def projection_works(python: Path) -> bool:
    return python.is_file() and subprocess.run(
        [str(python), "-I", "-c", PROJECTION_CHECK], stdout=sys.stderr,
        stderr=sys.stderr, check=False
    ).returncode == 0


def main() -> None:
    NATIVE.mkdir(exist_ok=True)
    prefix = NATIVE / "env"
    python = prefix / "bin/python"
    with (NATIVE / "install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not projection_works(python):
            manager = manager_path()
            action = "install" if (prefix / "conda-meta/history").is_file() else "create"
            env = dict(os.environ, MAMBA_ROOT_PREFIX=str(NATIVE / "mamba"),
                       CONDA_PKGS_DIRS=str(NATIVE / "packages"))
            subprocess.run([str(manager), action, "--yes", "--prefix", str(prefix),
                            "--override-channels", "--channel", "conda-forge", "python=3.11",
                            "vampyr", "pip"], check=True, env=env, stdout=sys.stderr)
            if not projection_works(python):
                raise RuntimeError("The installed VAMPyR environment failed its 2D projection check.")
    print(python)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"VAMPyR setup failed: {exc}")
