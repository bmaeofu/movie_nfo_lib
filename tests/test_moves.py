"""Tests for the central movie move implementation (movie_metadata.moves)."""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path

import pytest

from movie_metadata import moves


def _write(path: Path, data: bytes = b"payload") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _symlink_or_skip(link: Path, target: Path, *, target_is_directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except OSError as exc:
        pytest.skip(f"symlink creation not permitted on this host: {exc}")


# ---- low-level primitives -------------------------------------------------


def test_conflict_leaves_both_files_untouched(tmp_path: Path) -> None:
    source = _write(tmp_path / "source.mkv", b"SOURCE")
    destination = _write(tmp_path / "dest.mkv", b"EXISTING")
    lines: list[str] = []

    moved, kind = moves.safe_move_file(source, destination, lines.append)

    assert (moved, kind) == (False, "conflict")
    assert source.read_bytes() == b"SOURCE"
    assert destination.read_bytes() == b"EXISTING"


def test_same_filesystem_move_is_a_single_rename(tmp_path: Path, monkeypatch) -> None:
    source = _write(tmp_path / "source.mkv", b"payload")
    destination = tmp_path / "dest.mkv"

    def fail_copy(*_args, **_kwargs):
        raise AssertionError("copy2 called on a same-device move")

    monkeypatch.setattr(moves.shutil, "copy2", fail_copy)

    moved, kind = moves.safe_move_file(source, destination, lambda _m: None)

    assert (moved, kind) == (True, "rename")
    assert destination.read_bytes() == b"payload"
    assert not source.exists()


def test_non_cross_device_rename_error_does_not_copy(tmp_path: Path, monkeypatch) -> None:
    source = _write(tmp_path / "source.mkv", b"payload")
    destination = tmp_path / "dest.mkv"
    copy_calls: list[tuple] = []

    def fail_rename(src, dst):
        raise OSError(errno.EACCES, "permission denied")

    def record_copy(*args, **kwargs):
        copy_calls.append((args, kwargs))
        raise AssertionError("copy2 must not run for a non-cross-device failure")

    monkeypatch.setattr(moves.os, "rename", fail_rename)
    monkeypatch.setattr(moves.shutil, "copy2", record_copy)

    moved, kind = moves.safe_move_file(source, destination, lambda _m: None)

    assert (moved, kind) == (False, "error")
    assert copy_calls == []
    assert source.read_bytes() == b"payload"
    assert not destination.exists()


def test_unavailable_source_size_is_an_error(tmp_path: Path) -> None:
    destination = tmp_path / "dest.mkv"

    moved, kind = moves.safe_move_file(tmp_path / "missing.mkv", destination, lambda _m: None)

    assert (moved, kind) == (False, "error")
    assert not destination.exists()


def test_unavailable_destination_size_is_not_a_success(tmp_path: Path, monkeypatch) -> None:
    source = _write(tmp_path / "source.mkv", b"payload")
    destination = tmp_path / "dest.mkv"
    real_size = moves._size

    def size(path):
        if os.path.basename(str(path)) == destination.name:
            return None
        return real_size(path)

    monkeypatch.setattr(moves, "_size", size)

    moved, kind = moves.safe_move_file(source, destination, lambda _m: None)

    assert (moved, kind) == (False, "error")
    assert source.read_bytes() == b"payload"
    assert not destination.exists()


def test_rename_size_mismatch_restores_source(tmp_path: Path, monkeypatch) -> None:
    source = _write(tmp_path / "source.mkv", b"payload")
    destination = tmp_path / "dest.mkv"
    real_size = moves._size
    lines: list[str] = []

    def size(path):
        if os.path.basename(str(path)) == destination.name:
            return 99999
        return real_size(path)

    monkeypatch.setattr(moves, "_size", size)

    moved, kind = moves.safe_move_file(source, destination, lines.append)

    assert (moved, kind) == (False, "error")
    assert source.read_bytes() == b"payload"
    assert not destination.exists()
    assert any("VERIFY ERROR" in line and "restored" in line for line in lines)


def test_copy_fallback_verifies_and_removes_source(tmp_path: Path, monkeypatch) -> None:
    source = _write(tmp_path / "source.mkv", b"payload")
    destination = tmp_path / "dest.mkv"
    real_rename = os.rename
    calls = {"n": 0}

    def rename_first_cross_device(src, dst):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError(errno.EXDEV, "cross-device")
        return real_rename(src, dst)

    monkeypatch.setattr(moves.os, "rename", rename_first_cross_device)
    lines: list[str] = []

    moved, kind = moves.safe_move_file(source, destination, lines.append)

    assert (moved, kind) == (True, "copy"), lines
    assert destination.read_bytes() == b"payload"
    assert not source.exists()
    assert [name for name in os.listdir(tmp_path) if ".partial-" in name] == []


def test_copy_fallback_source_removal_failure_is_error(tmp_path: Path, monkeypatch) -> None:
    source = _write(tmp_path / "source.mkv", b"payload")
    destination = tmp_path / "dest.mkv"
    real_rename = os.rename
    real_remove = os.remove
    calls = {"n": 0}

    def rename_first_cross_device(src, dst):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError(errno.EXDEV, "cross-device")
        return real_rename(src, dst)

    def remove_all_but_source(path):
        if os.fspath(path) == os.fspath(source):
            raise OSError(errno.EACCES, "cannot remove source")
        return real_remove(path)

    monkeypatch.setattr(moves.os, "rename", rename_first_cross_device)
    monkeypatch.setattr(moves.os, "remove", remove_all_but_source)

    moved, kind = moves.safe_move_file(source, destination, lambda _m: None)

    assert (moved, kind) == (False, "error")
    assert source.read_bytes() == b"payload"
    assert not destination.exists()


# ---- sibling discovery and set helpers -----------------------------------


def test_find_related_files_ignores_directories(tmp_path: Path) -> None:
    _write(tmp_path / "Film.mkv", b"movie")
    _write(tmp_path / "Film.nfo", b"nfo")
    (tmp_path / "Film.txt").mkdir()
    _write(tmp_path / "Other.mkv", b"other")

    related = moves.find_related_files(tmp_path / "Film.mkv")

    assert set(related) == {"Film.mkv", "Film.nfo"}


def test_find_related_files_ignores_symlinks(tmp_path: Path) -> None:
    _write(tmp_path / "Film.mkv", b"movie")
    _write(tmp_path / "Film.nfo", b"nfo")
    external = _write(tmp_path / "external.txt", b"external")
    _symlink_or_skip(tmp_path / "Film.txt", external)
    _symlink_or_skip(tmp_path / "Film.srt", tmp_path / "missing-target.srt")

    related = moves.find_related_files(tmp_path / "Film.mkv")

    assert set(related) == {"Film.mkv", "Film.nfo"}


def test_find_related_files_does_not_return_case_duplicates(tmp_path: Path) -> None:
    _write(tmp_path / "Film A.mkv", b"movie")
    _write(tmp_path / "Film A.TXT", b"text")

    related = moves.find_related_files(tmp_path / "film a.mkv")
    folded = [name.casefold() for name in related]

    assert len(folded) == len(set(folded))
    assert {name.casefold() for name in related} == {"film a.mkv", "film a.txt"}


def test_move_set_moves_all_existing_siblings(tmp_path: Path) -> None:
    source_dir = tmp_path / "src"
    dest_dir = tmp_path / "dst"
    _write(source_dir / "A.mkv", b"movie")
    _write(source_dir / "A.txt", b"text")
    _write(source_dir / "A.nfo", b"nfo")
    _write(dest_dir / "A.nfo", b"existing nfo")
    lines: list[str] = []

    moved, conflicts, errors = moves.move_set(
        source_dir / "A.mkv", dest_dir, dry_run=False, log=lines.append
    )

    assert (moved, conflicts, errors) == (2, 1, 0)
    assert (dest_dir / "A.mkv").read_bytes() == b"movie"
    assert (dest_dir / "A.txt").read_bytes() == b"text"
    assert (dest_dir / "A.nfo").read_bytes() == b"existing nfo"
    assert (source_dir / "A.nfo").read_bytes() == b"nfo"


def test_move_set_uses_optional_permission_callback(tmp_path: Path) -> None:
    source_dir = tmp_path / "src"
    dest_dir = tmp_path / "dst"
    _write(source_dir / "A.mkv", b"movie")
    calls: list[tuple[str, str]] = []

    moved, conflicts, errors = moves.move_set(
        source_dir / "A.mkv",
        dest_dir,
        dry_run=False,
        log=lambda _m: None,
        copy_dir_permissions=lambda src, dst: calls.append((src, dst)),
    )

    assert (moved, conflicts, errors) == (1, 0, 0)
    assert calls == [(str(source_dir), str(dest_dir))]


def test_move_set_atomic_rolls_back_on_mid_set_failure(tmp_path: Path, monkeypatch) -> None:
    source_dir = tmp_path / "src"
    dest_dir = tmp_path / "dst"
    _write(source_dir / "A.mkv", b"movie")
    _write(source_dir / "A.txt", b"text")
    real_move = moves.safe_move_file
    calls = {"n": 0}
    permissions: list[tuple[str, str]] = []
    lines: list[str] = []

    def fail_second(source, destination, log):
        calls["n"] += 1
        if calls["n"] == 2:
            return False, "error"
        return real_move(source, destination, log)

    monkeypatch.setattr(moves, "safe_move_file", fail_second)

    result = moves.move_set_atomic(
        source_dir / "A.mkv",
        dest_dir,
        dry_run=False,
        log=lines.append,
        copy_dir_permissions=lambda src, dst: permissions.append((src, dst)),
    )

    assert not result.ok
    assert result.files_rolled_back == 1
    assert sorted(os.listdir(source_dir)) == ["A.mkv", "A.txt"]
    assert not dest_dir.exists()
    assert permissions == [(str(source_dir), str(dest_dir))]
    assert any("ROLLBACK" in line for line in lines)


def test_missing_destination_directory_leaves_source_intact(tmp_path: Path) -> None:
    source = _write(tmp_path / "source.mkv", b"payload")
    destination = tmp_path / "missing" / "dest.mkv"

    moved, kind = moves.safe_move_file(source, destination, lambda _m: None)

    assert (moved, kind) == (False, "error")
    assert source.read_bytes() == b"payload"
    assert not destination.parent.exists()


# ---- DVBviewer-compatible move_recordings --------------------------------


def test_move_recordings_moves_recording_with_sidecars_and_skips_genre_root(
    tmp_path: Path,
) -> None:
    root = tmp_path / "tv"
    genre = root / "DokHD"
    target = root / "KrimiHD"
    target.mkdir(parents=True)
    movie = _write(genre / "Film.mkv", b"film")
    _write(genre / "Film.nfo", b"metadata")
    _write(genre / "Film.txt", b"epg")
    other = _write(genre / "Other.mkv", b"other")

    result = moves.move_recordings([genre, movie], target, root=root)

    assert len(result.moved) == 1
    assert result.moved[0] == {
        "path": str(movie.resolve()),
        "target": str((target / movie.name).resolve()),
        "files": ["Film.mkv", "Film.nfo", "Film.txt"],
        "kind": "recording",
    }
    assert any(item["reason"] == "genre root cannot be moved" for item in result.skipped)
    assert (target / "Film.mkv").read_bytes() == b"film"
    assert (target / "Film.nfo").read_bytes() == b"metadata"
    assert (target / "Film.txt").read_bytes() == b"epg"
    assert other.exists()
    assert not movie.exists()


def test_move_recordings_moves_directory_tree(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    series = root / "SerienHD" / "Series"
    target = root / "DokHD"
    target.mkdir(parents=True)
    episode = _write(series / "Season 1" / "Episode.mkv", b"episode")
    _write(series / "series.nfo", b"series metadata")

    result = moves.move_recordings([series], target, root=root)

    assert len(result.moved) == 1
    assert result.moved[0]["kind"] == "directory"
    assert result.moved[0]["files"] == ["Series"]
    assert (target / "Series" / "Season 1" / episode.name).read_bytes() == b"episode"
    assert (target / "Series" / "series.nfo").exists()
    assert not series.exists()


def test_move_recordings_enforces_root_containment(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    target = root / "KrimiHD"
    target.mkdir()
    outside_movie = _write(outside / "Evil.mkv", b"evil")

    result = moves.move_recordings([outside_movie, root], target, root=root)

    assert result.moved == ()
    assert len(result.skipped) == 2
    assert all("outside the media root" in item["reason"] for item in result.skipped)
    assert outside_movie.exists()


def test_move_recordings_rejects_target_outside_root(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    outside_target = tmp_path / "outside-target"
    outside_target.mkdir()

    result = moves.move_recordings([], outside_target, root=root)

    assert result.moved == ()
    assert len(result.errors) == 1
    assert result.errors[0]["path"] == str(outside_target)
    assert "target is outside the media root" in result.errors[0]["error"]


def test_move_recordings_conflict_leaves_source_intact(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    source_dir = root / "DokHD"
    target = root / "KrimiHD"
    movie = _write(source_dir / "Film.mkv", b"NEW")
    _write(target / "Film.mkv", b"EXISTING")
    _write(source_dir / "Film.nfo", b"NEW NFO")

    result = moves.move_recordings([movie], target, root=root)

    assert result.moved == ()
    assert len(result.skipped) == 1
    assert result.skipped[0]["reason"] == "target already contains a recording sidecar"
    assert (target / "Film.mkv").read_bytes() == b"EXISTING"
    assert movie.read_bytes() == b"NEW"


def test_move_recordings_directory_conflict_leaves_source_intact(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    series = root / "SerienHD" / "Series"
    target = root / "DokHD"
    _write(series / "Episode.mkv", b"NEW")
    (target / "Series").mkdir(parents=True)

    result = moves.move_recordings([series], target, root=root)

    assert result.moved == ()
    assert result.skipped[0]["reason"] == "target already contains Series"
    assert (series / "Episode.mkv").read_bytes() == b"NEW"


def test_move_recordings_sibling_symlink_missing_destination_is_lexists_safe(
    tmp_path: Path,
) -> None:
    root = tmp_path / "tv"
    source_dir = root / "DokHD"
    target = root / "KrimiHD"
    movie = _write(source_dir / "Film.mkv", b"NEW")
    target.mkdir(parents=True)
    _symlink_or_skip(target / "Film.mkv", target / "missing-target.mkv")

    result = moves.move_recordings([movie], target, root=root)

    assert result.moved == ()
    assert len(result.skipped) == 1
    assert os.path.lexists(target / "Film.mkv")
    assert movie.read_bytes() == b"NEW"


def test_move_recordings_rejects_source_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    source_dir = root / "DokHD"
    target = root / "KrimiHD"
    target.mkdir(parents=True)
    real_movie = _write(source_dir / "Film.mkv", b"film")
    link = source_dir / "Link.mkv"
    _symlink_or_skip(link, real_movie)

    result = moves.move_recordings([link], target, root=root)

    assert result.moved == ()
    assert len(result.skipped) == 1
    assert result.skipped[0]["reason"] == "source is a symlink"
    assert real_movie.exists()
    assert not (target / "Link.mkv").exists()


def test_move_recordings_rolls_back_partial_recording_set(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "tv"
    source_dir = root / "DokHD"
    target = root / "KrimiHD"
    target.mkdir(parents=True)
    movie = _write(source_dir / "Film.mkv", b"film")
    _write(source_dir / "Film.nfo", b"metadata")
    _write(source_dir / "Film.txt", b"epg")
    real_move = moves.safe_move_file
    calls = {"n": 0}

    def fail_second(source, destination, log):
        calls["n"] += 1
        if calls["n"] == 2:
            return False, "error"
        return real_move(source, destination, log)

    monkeypatch.setattr(moves, "safe_move_file", fail_second)

    result = moves.move_recordings([movie], target, root=root)

    assert result.moved == ()
    assert len(result.errors) == 1
    assert result.errors[0]["path"] == str(movie.resolve())
    assert "error" in result.errors[0]["error"]
    assert "Film.nfo" in result.errors[0]["error"]
    assert sorted(os.listdir(source_dir)) == ["Film.mkv", "Film.nfo", "Film.txt"]
    assert os.listdir(target) == []


def test_move_recordings_independent_partial_success_batch(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "tv"
    source_dir = root / "DokHD"
    target = root / "KrimiHD"
    target.mkdir(parents=True)
    bad = _write(source_dir / "Bad.mkv", b"bad")
    good_one = _write(source_dir / "Good1.mkv", b"one")
    good_two = _write(source_dir / "Good2.mkv", b"two")
    real_move = moves.safe_move_file

    def fail_bad(source, destination, log):
        if Path(source).name == "Bad.mkv" and Path(destination).parent == target:
            return False, "error"
        return real_move(source, destination, log)

    monkeypatch.setattr(moves, "safe_move_file", fail_bad)

    result = moves.move_recordings([bad, good_one, good_two], target, root=root)

    assert len(result.errors) == 1
    assert result.errors[0]["path"] == str(bad.resolve())
    moved_names = {Path(entry["path"]).name for entry in result.moved}
    assert moved_names == {"Good1.mkv", "Good2.mkv"}
    assert bad.read_bytes() == b"bad"
    assert not good_one.exists()
    assert not good_two.exists()
    assert (target / "Good1.mkv").read_bytes() == b"one"
    assert (target / "Good2.mkv").read_bytes() == b"two"


# ---- DVBviewer-compatible undo --------------------------------------------


def test_undo_roundtrip_restores_recording_and_directory(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    source_dir = root / "DokHD"
    series = root / "SerienHD" / "Series"
    target = root / "KrimiHD"
    target.mkdir(parents=True)
    movie = _write(source_dir / "Film.mkv", b"film")
    _write(source_dir / "Film.nfo", b"metadata")
    episode = _write(series / "Episode.mkv", b"episode")
    manifest = tmp_path / "state" / "last-media-move.json"

    result = moves.move_recordings([movie, series], target, root=root)
    assert len(result.moved) == 2
    moves.save_last_move(manifest, result)
    assert json.loads(manifest.read_text(encoding="utf-8")) == {"moves": list(result.moved)}

    undone = moves.undo_last_move(manifest, root=root)

    assert undone.errors == ()
    assert movie.read_bytes() == b"film"
    assert (source_dir / "Film.nfo").read_bytes() == b"metadata"
    assert episode.read_bytes() == b"episode"
    assert not (target / "Film.mkv").exists()
    assert not (target / "Series").exists()
    assert not manifest.exists()


def test_undo_refuses_when_source_was_recreated(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    source_dir = root / "DokHD"
    target = root / "KrimiHD"
    target.mkdir(parents=True)
    movie = _write(source_dir / "Film.mkv", b"original")
    manifest = tmp_path / "state" / "last-media-move.json"
    result = moves.move_recordings([movie], target, root=root)
    moves.save_last_move(manifest, result)
    movie.write_bytes(b"newer recording")

    undone = moves.undo_last_move(manifest, root=root)

    assert undone.errors
    assert movie.read_bytes() == b"newer recording"
    assert (target / movie.name).read_bytes() == b"original"
    assert manifest.exists()


def test_undo_rolls_back_when_a_sidecar_restore_fails(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "tv"
    source_dir = root / "DokHD"
    target = root / "KrimiHD"
    target.mkdir(parents=True)
    movie = _write(source_dir / "Film.mkv", b"film")
    sidecar = _write(source_dir / "Film.nfo", b"metadata")
    manifest = tmp_path / "state" / "last-media-move.json"
    result = moves.move_recordings([movie], target, root=root)
    moves.save_last_move(manifest, result)
    original_move = moves.safe_move_file

    def fail_sidecar_restore(source_path, target_path, log):
        if (
            Path(source_path).name == sidecar.name
            and Path(source_path).parent.resolve() == target.resolve()
        ):
            return False, "error"
        return original_move(source_path, target_path, log)

    monkeypatch.setattr(moves, "safe_move_file", fail_sidecar_restore)

    undone = moves.undo_last_move(manifest, root=root)

    assert undone.errors
    assert not movie.exists()
    assert not sidecar.exists()
    assert (target / movie.name).read_bytes() == b"film"
    assert (target / sidecar.name).read_bytes() == b"metadata"
    assert manifest.exists()
