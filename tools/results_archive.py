"""Materialize published records from results.zip in a source checkout (macOS or Linux)."""
from __future__ import annotations

import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import stat
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]


def experiment_output(root: Path, name: str) -> Path:
    """Keep fresh direct-script measurements separate from published records."""
    compact = (root / "configs/selected_on_validation.json").is_file() or (root / "results.zip").is_file()
    base = root / "runs/experiments" if compact else root / "results"
    return base / name


def ensure_for_paths(root: Path, *paths: Path) -> None:
    """Restore records only when an input refers to the published results tree."""
    results = (root / "results").resolve()
    if any(Path(path).resolve().is_relative_to(results) for path in paths if path is not None):
        ensure_results(root)


def _relative(name: str) -> Path:
    parts = name.split("/")
    if parts[0] != "results" or any(part in ("", ".", "..") for part in parts) or "\\" in name:
        raise ValueError(f"Invalid results archive path: {name}")
    return Path(*parts)


def _members(archive: ZipFile) -> dict:
    files = {}
    directories = {"results"}
    seen = set()
    for entry in archive.infolist():
        name = entry.filename.removesuffix("/")
        relative = _relative(name)
        kind = stat.S_IFMT(entry.external_attr >> 16)
        expected_kind = stat.S_IFDIR if entry.is_dir() else stat.S_IFREG
        if name in seen or kind not in (0, expected_kind):
            raise ValueError(f"Duplicate or unsupported archive member: {name}")
        seen.add(name)
        directories.update(str(parent) for parent in relative.parents)
        if entry.is_dir():
            directories.add(name)
        else:
            files[name] = entry
    if not files or directories.intersection(files):
        raise ValueError("The archive must contain regular files under results/ without path conflicts.")
    return files


def _local_file(root: Path, name: str) -> Path:
    relative = _relative(name)
    path = root / relative
    for parent in relative.parents:
        folder = root / parent
        if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
            raise ValueError(f"Cannot restore through a non-directory or symbolic link: {folder}")
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"Expected a regular results file: {path}")
    return path


def _hash(stream) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def _synchronize(root: Path, archive: ZipFile, cache: Path, verify: bool) -> set[str]:
    entries = _members(archive)
    state = cache / "members.json"
    previous = json.loads(state.read_text(encoding="utf-8")) if state.is_file() else {}
    # Compare before changing anything. An interrupted update can be resumed because
    # each file is either the previously installed version or the incoming version.
    published = {}
    for name, entry in entries.items():
        with archive.open(entry) as stream:
            published[name] = _hash(stream)
    fresh_tree = not (root / "results").exists()
    current_release = published == previous
    install, remove = [], []
    for name in sorted(previous.keys() | published.keys()):
        path = _local_file(root, name)
        actual = None
        if path.is_file():
            with path.open("rb") as stream:
                actual = _hash(stream)
        incoming = published.get(name)
        if actual == incoming:
            continue
        if actual is None:
            if verify and current_release and not fresh_tree:
                raise ValueError(f"Missing published record: {name}")
            install.append(name)
        elif actual == previous.get(name):
            if incoming is None:
                remove.append(name)
            else:
                install.append(name)
        elif verify or incoming != previous.get(name):
            raise ValueError(f"Local results differ: {name}. Move the edited file aside before restoring.")
        # Unchanged archive members may have local edits. Ordinary readers retain
        # them, while release verification above reports the difference.

    if not install and not remove and current_release:
        return set(published)

    pending = cache / "pending"
    if pending.exists():
        shutil.rmtree(pending)
    pending.mkdir()
    try:
        for name in install:
            target = pending / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entries[name]) as source, target.open("wb") as dest:
                shutil.copyfileobj(source, dest)
        if fresh_tree:
            (pending / "results").replace(root / "results")
        else:
            for name in install:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                (pending / name).replace(path)
            for name in remove:
                (root / name).unlink()
        marker = pending / "members.json"
        marker.write_text(json.dumps(published, sort_keys=True), encoding="utf-8")
        marker.replace(state)
    finally:
        shutil.rmtree(pending)
    return set(published)


def ensure_results(root: Path = ROOT, *, verify: bool = False) -> set[str]:
    """Install/update published files and return archived names; preserve directory-only checkouts."""
    root = Path(root).resolve()
    bundle = root / "results.zip"
    if not bundle.is_file():
        if not (root / "results").is_dir():
            raise FileNotFoundError(f"No published results found in {root}/results.zip or results/")
        return set()
    cache = root / ".results-cache"
    if cache.is_symlink():
        raise ValueError(f"Refusing a symlinked results cache: {cache}")
    cache.mkdir(exist_ok=True)
    with (cache / "lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        with ZipFile(bundle) as archive:
            return _synchronize(root, archive, cache, verify)


if __name__ == "__main__":
    ensure_results()
    print(f"Published results are available in {ROOT / 'results'}")
