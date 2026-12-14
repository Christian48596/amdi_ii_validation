#!/usr/bin/env python3
"""Generate the release SHA-256 manifest reproducibly on Linux or macOS."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "MANIFEST.sha256"

SKIP_DIRECTORIES = {
    ".git",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "__pycache__",
    "IMG_CI",
    "IMG_TEST",
    "reproduced_results",
    "runs",
    ".venv",
    ".amdi-native",
    ".results-cache",
}
SKIP_NAMES = {"MANIFEST.sha256", ".DS_Store", ".git"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def release_files():
    compact = (ROOT / "results.zip").is_file()
    for directory, subdirs, names in os.walk(ROOT):
        base = Path(directory)
        subdirs[:] = [
            name for name in subdirs
            if name not in SKIP_DIRECTORIES and not name.endswith(".egg-info")
            and (base / name).relative_to(ROOT).parts != ("data", "study")
            and not (compact and base == ROOT and name in {"results", "IMG"})
        ]
        for name in names:
            path = base / name
            if name not in SKIP_NAMES and path.suffix not in {".pyc", ".pyo"}:
                yield path


def pack_results() -> None:
    source = ROOT / "results"
    if source.is_symlink() or not source.is_dir():
        raise SystemExit("Expand results.zip with python3 tools/results_archive.py before editing the published records.")
    files = []
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise SystemExit(f"Cannot package a symbolic link: {path.relative_to(ROOT)}")
        if path.is_file() and not any(part.startswith(".") or part == "__pycache__"
                                      for part in path.relative_to(source).parts):
            files.append(path)
    if not files:
        raise SystemExit("The results directory is empty.")
    with NamedTemporaryFile(dir=ROOT, prefix=".results-", suffix=".tmp", delete=False) as staging:
        temporary = Path(staging.name)
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            for path in files:
                member = ZipInfo(path.relative_to(ROOT).as_posix(), (1980, 1, 1, 0, 0, 0))
                member.create_system = 3
                member.external_attr = 0o100644 << 16
                archive.writestr(member, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
        temporary.chmod(0o644)
        temporary.replace(ROOT / "results.zip")
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Packed {len(files)} published records in results.zip.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack-results", action="store_true",
                        help="rebuild results.zip from the local results/ directory before hashing the release")
    if parser.parse_args().pack_results:
        pack_results()
    files = sorted(release_files(), key=lambda path: path.relative_to(ROOT).as_posix())
    lines = [
        f"{sha256(path)}  ./{path.relative_to(ROOT).as_posix()}"
        for path in files
    ]
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT.relative_to(ROOT)} with {len(lines)} entries.")


if __name__ == "__main__":
    main()
