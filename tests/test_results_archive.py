"""Installation, integrity and update checks for the recorded-results bundle."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import stat
from zipfile import ZipFile, ZipInfo

import pytest

from tools.results_archive import ensure_for_paths, ensure_results


def pack(root, files):
    with ZipFile(root / "results.zip", "w") as archive:
        for path, content in files.items():
            archive.writestr("results/" + path, content)


def test_fresh_concurrent_install_and_directory_only(tmp_path):
    pack(tmp_path, {"a/b.csv": "data", "c": "summary"})
    ensure_for_paths(tmp_path, tmp_path / "runs/output")
    assert not (tmp_path / "results").exists()
    with ThreadPoolExecutor(max_workers=4) as pool:
        installs = list(pool.map(ensure_results, [tmp_path] * 4))
    assert all(records == {"results/a/b.csv", "results/c"} for records in installs)
    assert (tmp_path / "results/a/b.csv").read_text() == "data"
    (tmp_path / "results.zip").unlink()
    assert ensure_results(tmp_path, verify=True) == set()


def test_update_and_recover_after_partial_install(tmp_path, monkeypatch):
    pack(tmp_path, {"a": "old", "b": "old", "obsolete": "old"})
    ensure_results(tmp_path)
    data = tmp_path / "results"
    (data / "my-notes").write_text("local")
    pack(tmp_path, {"a": "new", "b": "new", "added": "new"})
    original = Path.replace

    def interrupt(self, target):
        if target == data / "b":
            raise OSError("interrupted")
        return original(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            ensure_results(tmp_path)
    ensure_results(tmp_path, verify=True)
    assert {p.name: p.read_text() for p in data.iterdir()} == {
        "a": "new", "b": "new", "added": "new", "my-notes": "local",
    }


def test_edited_cache_and_conflicting_update(tmp_path):
    pack(tmp_path, {"a": "old", "b": "old"})
    ensure_results(tmp_path)
    a = tmp_path / "results/a"
    a.write_text("my changes")
    ensure_results(tmp_path)
    with pytest.raises(ValueError, match="results/a"):
        ensure_results(tmp_path, verify=True)
    pack(tmp_path, {"a": "new", "b": "new"})
    with pytest.raises(ValueError, match="results/a"):
        ensure_results(tmp_path)
    assert a.read_text() == "my changes"
    assert (tmp_path / "results/b").read_text() == "old"
    a.unlink()
    ensure_results(tmp_path, verify=True)
    assert a.read_text() == "new"
    a.unlink()
    with pytest.raises(ValueError, match="Missing published record"):
        ensure_results(tmp_path, verify=True)
    ensure_results(tmp_path)
    assert a.read_text() == "new"


@pytest.mark.parametrize("path", ["../bad", "/absolute", "results/../escape", "results//bad", "results/a\\b"])
def test_unsafe_archive_paths(tmp_path, path):
    with ZipFile(tmp_path / "results.zip", "w") as archive:
        archive.writestr(path, "bad")
    with pytest.raises(ValueError, match="Invalid results archive path"):
        ensure_results(tmp_path)
    assert not (tmp_path / "results").exists()


def test_archive_and_existing_symlinks_are_rejected(tmp_path):
    with ZipFile(tmp_path / "results.zip", "w") as archive:
        info = ZipInfo("results/data")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(info, "elsewhere")
    with pytest.raises(ValueError, match="unsupported"):
        ensure_results(tmp_path)
    pack(tmp_path, {"data/file": "content"})
    (tmp_path / "results").mkdir()
    (tmp_path / "results/data").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="symbolic link"):
        ensure_results(tmp_path)
    assert not (tmp_path / "file").exists()


def test_duplicate_member_is_rejected_before_install(tmp_path):
    with ZipFile(tmp_path / "results.zip", "w") as archive:
        archive.writestr("results/log.csv", "first")
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr("results/log.csv", "second")
    with pytest.raises(ValueError, match="Duplicate"):
        ensure_results(tmp_path)
    assert not (tmp_path / "results").exists()


def test_updated_archive_preserves_edited_retired_record(tmp_path):
    pack(tmp_path, {"keep": "one", "retired": "unchanged"})
    ensure_results(tmp_path)
    retired = tmp_path / "results/retired"
    retired.write_text("unpublished observations")
    pack(tmp_path, {"keep": "two"})
    with pytest.raises(ValueError, match="results/retired"):
        ensure_results(tmp_path)
    assert retired.read_text() == "unpublished observations"
    assert (tmp_path / "results/keep").read_text() == "one"


def test_direct_calculations_use_separate_outputs_in_compact_checkouts(tmp_path):
    from tools.results_archive import experiment_output

    assert experiment_output(tmp_path, "holdout") == tmp_path / "results/holdout"
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/selected_on_validation.json").write_text("{}")
    assert experiment_output(tmp_path, "holdout") == tmp_path / "runs/experiments/holdout"
