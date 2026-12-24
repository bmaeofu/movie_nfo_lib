"""Single movie move implementation for all media-library consumers.

This module owns every media-library movie move:

* low-level primitives ``safe_move_file`` / ``safe_move_dir`` — never overwrite,
  verify the destination size, fall back to a copy only on a confirmed
  cross-device rename error, and restore/clean up on verification failure;
* sibling discovery ``find_related_files`` using the shared suffix table;
* sibling-set helpers ``move_set`` / ``move_set_atomic``;
* the persistent transaction/undo API ``list_directories`` /
  ``move_recordings`` / ``save_last_move`` / ``undo_last_move``.

Directory permission copying is injected as an optional callback so the
library stays independent of ``avior_dedup``. Out of scope on purpose:
``move_transcoded/cleanup.py`` (injected ``MemFs`` merge/collapse),
``add_rating/scanner.py::_rename_cleaned_sibling_set`` (in-place filename
cleanup), state/config/plan writes, and DVBviewer pool maintenance.
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from movie_metadata.suffixes import ALL_SUFFIXES, strip_to_stem


def _noop(_message: str) -> None:
    pass


def _size(path: str | os.PathLike[str]) -> int | None:
    """File size in bytes, or None when unavailable."""
    try:
        return os.path.getsize(path)
    except OSError:
        return None


def _is_cross_device_error(exc: OSError) -> bool:
    """Only a confirmed cross-device rename failure may fall back to copying."""
    if exc.errno == errno.EXDEV:
        return True
    # Windows ERROR_NOT_SAME_DEVICE.
    return getattr(exc, "winerror", None) == 17


def safe_move_file(
    source: str | os.PathLike[str],
    dest: str | os.PathLike[str],
    log: Callable[[str], None],
) -> tuple[bool, str]:
    """Move one file without ever overwriting or losing data.

    Returns ``(moved, kind)`` with kind in ``rename|copy|conflict|error``.
    Guarantees:
    * an existing destination is never overwritten (``os.rename`` would do so
      silently on Linux) — reported as ``conflict``;
    * the destination size is verified against the source;
    * on the copy fallback the source is deleted only after a verified copy;
    * the copy fallback is used only for a confirmed cross-device rename
      error (``EXDEV`` / Windows ``ERROR_NOT_SAME_DEVICE``), never for
      unrelated rename failures;
    * on any failure the source is left untouched.

    Failure mode after a committed rename: if the destination size does not
    match, the file is renamed back to ``source`` so nothing sits unverified at
    the destination with the source gone. If that restore fails, the caller
    gets ``(False, "error")`` with a CRITICAL log line — the file remains at
    the destination, unverified, and must not be counted as a success.
    """
    source = os.fspath(source)
    dest = os.fspath(dest)
    if os.path.lexists(dest):
        return False, "conflict"
    src_size = _size(source)
    if src_size is None:
        log(f"MOVE ERROR: {source} -> {dest} (source size unavailable)")
        return False, "error"
    try:
        os.rename(source, dest)
    except OSError as rename_exc:
        if not _is_cross_device_error(rename_exc):
            log(f"MOVE ERROR: {source} -> {dest} ({rename_exc}) — source left untouched")
            return False, "error"
        # cross-device: copy to a temp name, verify, then swap
        temporary = f"{dest}.partial-{uuid.uuid4().hex[:8]}"
        try:
            shutil.copy2(source, temporary)
            if _size(temporary) != src_size:
                raise OSError("size mismatch after copy")
            if os.path.lexists(dest):
                raise OSError("destination appeared during copy")
            os.rename(temporary, dest)
        except OSError as copy_exc:
            try:
                os.remove(temporary)
            except OSError:
                pass
            log(f"COPY ERROR: {source} -> {dest} ({copy_exc}) — source left untouched")
            return False, "error"
        if _size(dest) != src_size:
            try:
                os.remove(dest)
            except OSError:
                pass
            log(f"VERIFY ERROR: {dest} size mismatch after copy — source kept at {source}")
            return False, "error"
        try:
            os.remove(source)
        except OSError as remove_exc:
            log(f"WARNING: copied to {dest} but could not remove source {source} ({remove_exc})")
            try:
                os.remove(dest)
            except OSError:
                pass
            return False, "error"
        log(f"MOVE COPY: {source} -> {dest} (rename failed: {rename_exc})")
        return True, "copy"
    if _size(dest) != src_size:
        # rename committed, but the file at dest does not match the source:
        # put it back so the source is never gone with data unverified
        try:
            os.rename(dest, source)
        except OSError as restore_exc:
            log(f"VERIFY ERROR: {dest} size mismatch after rename; CRITICAL: "
                f"restore to {source} failed ({restore_exc}) — file left at "
                "the destination unverified")
            return False, "error"
        log(f"VERIFY ERROR: {dest} size mismatch after rename — "
            f"source restored to {source}")
        return False, "error"
    log(f"MOVE RENAME: {source} -> {dest}")
    return True, "rename"


def safe_move_dir(
    source: str | os.PathLike[str],
    dest: str | os.PathLike[str],
    log: Callable[[str], None],
) -> tuple[bool, str]:
    """Move one directory without ever overwriting or losing data.

    Same contract as ``safe_move_file`` for directories: an existing
    destination is a conflict (POSIX ``os.rename`` would silently replace an
    empty directory), the move is one atomic same-filesystem rename, and if
    the destination does not verify as the moved directory afterwards, the
    rename is rolled back. Cross-device directories are an error because no
    copy fallback is allowed for directories.
    """
    source = os.fspath(source)
    dest = os.fspath(dest)
    if os.path.lexists(dest):
        return False, "conflict"
    try:
        os.rename(source, dest)
    except OSError as exc:
        log(f"MOVE ERROR: {source} -> {dest} ({exc}) — source left untouched")
        return False, "error"
    if not os.path.isdir(dest):
        # rename committed, but the destination is not the directory we
        # moved: put it back so the source is never gone unverified
        try:
            os.rename(dest, source)
        except OSError as restore_exc:
            log(f"VERIFY ERROR: {dest} is not a directory; CRITICAL: "
                f"restore to {source} failed ({restore_exc})")
            return False, "error"
        log(f"VERIFY ERROR: {dest} is not a directory — source restored to {source}")
        return False, "error"
    log(f"MOVE DIR: {source} -> {dest}")
    return True, "rename"


def find_related_files(
    path: str | os.PathLike[str],
    directory_file_index: dict[str, dict[str, str]] | None = None,
) -> list[str]:
    """All regular files sharing the video's stem in the same directory.

    Returns basenames (the directory-list contract). ``directory_file_index``
    is shared by one scan/apply run so each directory is listed once.
    Directories and symlinks are skipped; the supplied filename is included
    when it is a regular file. Entries are deduplicated case-insensitively so
    a lowercase query on a case-insensitive filesystem cannot return the same
    on-disk file twice.
    """
    path = os.fspath(path)
    directory, filename = os.path.split(path)
    search_dir = directory or "."
    stem = strip_to_stem(filename)
    if directory_file_index is None:
        directory_file_index = {}
    cache_key = os.path.normcase(os.path.abspath(search_dir))
    index = directory_file_index.get(cache_key)
    if index is None:
        try:
            names = os.listdir(search_dir)
        except OSError:
            return []
        index = {}
        for name in names:
            full = os.path.join(search_dir, name)
            if os.path.isfile(full) and not os.path.islink(full):
                index[name.casefold()] = name
        directory_file_index[cache_key] = index

    lower_stem = stem.casefold()
    related: list[str] = []
    seen: set[str] = set()
    for suffix in ALL_SUFFIXES:
        found = index.get(lower_stem + suffix.casefold())
        if not found:
            continue
        folded = found.casefold()
        if folded in seen:
            continue
        full = os.path.join(search_dir, found)
        if not (os.path.isfile(full) and not os.path.islink(full)):
            continue
        related.append(found)
        seen.add(folded)

    supplied_full = os.path.join(search_dir, filename)
    if (
        filename.casefold() not in seen
        and os.path.isfile(supplied_full)
        and not os.path.islink(supplied_full)
    ):
        related.append(filename)
        seen.add(filename.casefold())
    return related


def move_set(
    video_path: str | os.PathLike[str],
    dst_dir: str | os.PathLike[str],
    dry_run: bool,
    log: Callable[[str], None],
    directory_file_index: dict[str, dict[str, str]] | None = None,
    copy_dir_permissions: Callable[[str, str], None] | None = None,
) -> tuple[int, int, int]:
    """Move the complete sibling set of ``video_path`` into ``dst_dir``."""
    video_path = os.fspath(video_path)
    dst_dir = os.fspath(dst_dir)
    related = find_related_files(video_path, directory_file_index)
    dst_exists = os.path.isdir(dst_dir)
    existing = (
        {name.casefold() for name in os.listdir(dst_dir)} if dst_exists else set()
    )

    moved = 0
    conflicts = 0
    errors = 0
    for name in related:
        source = os.path.join(os.path.dirname(video_path), name)
        dest = os.path.join(dst_dir, name)
        if name.casefold() in existing:
            log(f"CONFLICT: {source} -> {dest} (destination exists)")
            conflicts += 1
            continue
        if dry_run:
            log(f"WOULD MOVE: {source} -> {dest}")
            continue
        try:
            if not os.path.isdir(dst_dir):
                os.makedirs(dst_dir, exist_ok=True)
                # mirror the source dir's mode/ownership so Samba users can
                # manage the new directory (consumer supplies the callback)
                if copy_dir_permissions is not None:
                    copy_dir_permissions(os.path.dirname(video_path) or ".", dst_dir)
            moved_ok, kind = safe_move_file(source, dest, log)
            if kind == "conflict":
                # stale listing: the destination showed up after we checked
                log(f"CONFLICT: {source} -> {dest} (destination exists)")
                conflicts += 1
                continue
            if not moved_ok:
                errors += 1
                continue
            existing.add(name.casefold())
            moved += 1
        except OSError as exc:
            log(f"ERROR: {source} -> {dest} ({exc})")
            errors += 1

    return moved, conflicts, errors


@dataclass(frozen=True)
class AtomicMoveResult:
    """Outcome of an all-or-nothing sibling-set move."""

    ok: bool
    conflicts: int = 0
    errors: int = 0
    files_moved: int = 0
    files_rolled_back: int = 0
    reasons: tuple[str, ...] = ()


def move_set_atomic(
    video_path: str | os.PathLike[str],
    dst_dir: str | os.PathLike[str],
    dry_run: bool,
    log: Callable[[str], None],
    directory_file_index: dict[str, dict[str, str]] | None = None,
    copy_dir_permissions: Callable[[str, str], None] | None = None,
) -> AtomicMoveResult:
    """Move a video and every sibling, or move nothing at all.

    Preflight checks every source and destination. If any file fails during
    the move, already moved files are rolled back to their original directory.
    A set counts as successful only when every file arrived.
    """
    video_path = os.fspath(video_path)
    dst_dir = os.fspath(dst_dir)
    names = find_related_files(video_path, directory_file_index)
    source_dir = os.path.dirname(video_path) or "."
    sources = [os.path.join(source_dir, name) for name in names]
    reasons: list[str] = []
    conflicts = 0
    errors = 0

    if not os.path.isfile(video_path):
        errors += 1
        reasons.append(f"video missing: {video_path}")
    for source in sources:
        if not os.path.isfile(source):
            errors += 1
            reasons.append(f"source missing: {source}")
            continue
        destination = os.path.join(dst_dir, os.path.basename(source))
        if os.path.lexists(destination):
            conflicts += 1
            reasons.append(f"destination exists: {destination}")

    if reasons:
        log(f"RECLASSIFY SET ABORTED: {video_path} -> {dst_dir}: "
            + "; ".join(reasons))
        return AtomicMoveResult(False, conflicts, errors, 0, 0, tuple(reasons))

    if dry_run:
        for source in sources:
            log(f"WOULD MOVE: {source} -> "
                f"{os.path.join(dst_dir, os.path.basename(source))}")
        return AtomicMoveResult(True, 0, 0, len(sources), 0)

    created_dir = not os.path.isdir(dst_dir)
    if created_dir:
        try:
            os.makedirs(dst_dir, exist_ok=True)
            if copy_dir_permissions is not None:
                copy_dir_permissions(os.path.dirname(video_path) or ".", dst_dir)
        except OSError as exc:
            log(f"RECLASSIFY SET ERROR: cannot create {dst_dir}: {exc}")
            return AtomicMoveResult(False, 0, 1, 0, 0, (str(exc),))

    moved: list[tuple[str, str]] = []
    for source in sources:
        destination = os.path.join(dst_dir, os.path.basename(source))
        ok, kind = safe_move_file(source, destination, log)
        if ok:
            moved.append((source, destination))
            continue
        errors += 1
        reasons.append(f"{kind}: {source} -> {destination}")
        rolled_back = 0
        for original, current in reversed(moved):
            restored, _ = safe_move_file(current, original, log)
            if restored:
                rolled_back += 1
            else:
                reasons.append(f"rollback failed: {current} -> {original}")
        if created_dir:
            try:
                os.rmdir(dst_dir)
            except OSError:
                pass
        log(f"RECLASSIFY SET ROLLBACK: {video_path} -> {dst_dir}: "
            f"{rolled_back}/{len(moved)} file(s) restored")
        return AtomicMoveResult(False, conflicts, errors, len(moved),
                                rolled_back, tuple(reasons))

    return AtomicMoveResult(True, 0, 0, len(moved), 0)


@dataclass(frozen=True)
class MoveResult:
    moved: tuple[dict[str, object], ...] = ()
    skipped: tuple[dict[str, str], ...] = ()
    errors: tuple[dict[str, str], ...] = ()


def list_directories(root: str | os.PathLike[str]) -> list[str]:
    """The first level beneath root: the genre folders a recording moves to.

    Only direct children. A nested archive folder is reachable through its genre
    folder, and walking the whole tree took long enough over the share that the
    move dialog stayed empty.
    """
    try:
        base = Path(root).resolve(strict=True)
    except OSError:
        return []
    if not base.is_dir():
        return []
    try:
        children = sorted(base.iterdir())
    except OSError:
        return []
    return [
        entry.as_posix()
        for entry in children
        if entry.is_dir() and not entry.is_symlink()
    ]


def _inside(path: Path, root: Path) -> Path | None:
    try:
        resolved = path.resolve(strict=True)
        resolved.relative_to(root)
        return resolved
    except (OSError, ValueError):
        return None


def move_recordings(
    sources: Iterable[Path],
    target: Path,
    *,
    root: Path,
    log: Callable[[str], None] = _noop,
) -> MoveResult:
    """Move selected movie files (with sidecars) or dedicated series dirs.

    Genre folders are not move units: callers pass a movie recording or a
    dedicated series directory. All sources and the existing destination must
    resolve beneath root. Name conflicts are rejected; nothing is overwritten.
    """
    try:
        base = Path(root).resolve(strict=True)
    except OSError:
        return MoveResult(errors=({"path": str(root), "error": "media root is unavailable"},))
    destination = _inside(Path(target), base)
    if destination is None or not destination.is_dir():
        return MoveResult(errors=({"path": str(target), "error": "target is outside the media root or unavailable"},))

    moved: list[dict[str, object]] = []
    skipped: list[dict[str, str]] = []
    errors: list[dict[str, str]] = []
    seen: set[Path] = set()
    for supplied in sources:
        supplied_path = Path(supplied)
        # Check the supplied path before resolving: a symlink is never a move
        # unit, even when its target lies inside the root.
        if supplied_path.is_symlink():
            skipped.append({"path": str(supplied_path), "reason": "source is a symlink"})
            continue
        source = _inside(supplied_path, base)
        if source is None or source == base:
            skipped.append({"path": str(supplied_path), "reason": "source is outside the media root or is the root"})
            continue
        if source in seen:
            continue
        seen.add(source)
        is_directory = source.is_dir()
        if is_directory:
            # Refuse moving a top-level genre root; moving one series must not
            # move every title in a genre bucket.
            if source.parent == base:
                skipped.append({"path": str(source), "reason": "genre root cannot be moved"})
                continue
            entries: list[Path] = [source]
            destination_path = destination / source.name
        elif source.is_file():
            names = find_related_files(str(source))
            if source.name.casefold() not in {name.casefold() for name in names}:
                skipped.append({"path": str(source), "reason": "recording or sidecars are unavailable"})
                continue
            entries = [source.parent / name for name in sorted(names)]
            destination_path = destination / source.name
        else:
            skipped.append({"path": str(source), "reason": "source is not a file or directory"})
            continue
        if source.parent == destination:
            skipped.append({"path": str(source), "reason": "already in the target directory"})
            continue
        if is_directory:
            try:
                destination.relative_to(source)
            except ValueError:
                pass
            else:
                skipped.append({"path": str(source), "reason": "target is inside the source directory"})
                continue
        if is_directory and os.path.lexists(destination_path):
            skipped.append({"path": str(source), "reason": f"target already contains {destination_path.name}"})
            continue
        if not is_directory and any(os.path.lexists(destination / item.name) for item in entries):
            skipped.append({"path": str(source), "reason": "target already contains a recording sidecar"})
            continue
        moved_paths: list[Path] = []
        if is_directory:
            ok, kind = safe_move_dir(source, destination_path, log)
            if not ok:
                errors.append({"path": str(source), "error": f"{kind}: {source} -> {destination_path}"})
                continue
            moved_paths.append(destination_path)
        else:
            failed: tuple[Path, Path, str] | None = None
            for item in entries:
                destination_file = destination / item.name
                ok, kind = safe_move_file(item, destination_file, log)
                if ok:
                    moved_paths.append(destination_file)
                    continue
                failed = (item, destination_file, kind)
                break
            if failed is not None:
                item, destination_file, kind = failed
                rollback_errors: list[str] = []
                for moved_path in reversed(moved_paths):
                    restored, restore_kind = safe_move_file(
                        moved_path, source.parent / moved_path.name, log
                    )
                    if not restored:
                        rollback_errors.append(f"{moved_path.name}: {restore_kind}")
                detail = f"{kind}: {item} -> {destination_file}"
                if rollback_errors:
                    detail += f"; rollback failed: {'; '.join(rollback_errors)}"
                errors.append({"path": str(source), "error": detail})
                continue
        moved.append({"path": str(source), "target": str(destination_path),
                      "files": [p.name for p in entries],
                      "kind": "directory" if is_directory else "recording"})
    return MoveResult(tuple(moved), tuple(skipped), tuple(errors))


def save_last_move(path: Path, result: MoveResult) -> None:
    """Persist the latest successful move so it remains undoable after restart."""
    if not result.moved:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps({"moves": list(result.moved)}, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def undo_last_move(
    path: Path,
    *,
    root: Path,
    log: Callable[[str], None] = _noop,
) -> MoveResult:
    """Restore the last move only when every destination and source is safe."""
    try:
        base = Path(root).resolve(strict=True)
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
        moves = manifest["moves"]
        if not isinstance(moves, list) or not moves:
            raise ValueError("undo manifest is empty")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return MoveResult(errors=({"path": str(path), "error": f"undo information unavailable: {exc}"},))

    planned: list[tuple[str, Path, Path, list[str]]] = []
    for item in moves:
        if not isinstance(item, dict):
            return MoveResult(errors=({"path": str(path), "error": "malformed undo entry"},))
        try:
            source = Path(item["path"]).resolve()
            target = Path(item["target"]).resolve(strict=True)
            source.relative_to(base)
            target.relative_to(base)
            names = [str(name) for name in item["files"]]
            if any(name in {"", ".", ".."} or "/" in name or "\\" in name for name in names):
                raise ValueError("undo manifest contains an invalid file name")
            kind = str(item["kind"])
            if kind == "directory":
                if not target.is_dir() or source.exists():
                    raise ValueError(f"cannot restore directory {source}")
            elif kind == "recording":
                if not target.is_file() or source.exists():
                    raise ValueError(f"cannot restore recording {source}")
                destination_dir = target.parent
                if any(not (destination_dir / name).is_file() or (source.parent / name).exists() for name in names):
                    raise ValueError(f"recording sidecars changed since move: {source}")
            else:
                raise ValueError(f"unknown undo kind: {kind}")
            planned.append((kind, source, target, names))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return MoveResult(errors=({"path": str(item.get("path", path)), "error": str(exc)},))

    completed: list[tuple[str, Path, Path, list[str]]] = []
    try:
        for kind, source, target, names in planned:
            if kind == "directory":
                source.parent.mkdir(parents=True, exist_ok=True)
                moved, move_kind = safe_move_dir(target, source, log)
                if not moved:
                    raise OSError(f"{move_kind}: {target} -> {source}")
                completed.append((kind, source, target, names))
                continue
            restored: list[str] = []
            try:
                for name in names:
                    source_file = target.parent / name
                    original_file = source.parent / name
                    original_file.parent.mkdir(parents=True, exist_ok=True)
                    moved, move_kind = safe_move_file(source_file, original_file, log)
                    if not moved:
                        raise OSError(f"{move_kind}: {source_file} -> {original_file}")
                    restored.append(name)
            except OSError as exc:
                rollback_errors: list[str] = []
                for name in reversed(restored):
                    restored_back, back_kind = safe_move_file(
                        source.parent / name, target.parent / name, log
                    )
                    if not restored_back:
                        rollback_errors.append(f"{name}: {back_kind}")
                detail = str(exc)
                if rollback_errors:
                    detail += f"; rollback failed: {'; '.join(rollback_errors)}"
                raise OSError(detail) from exc
            completed.append((kind, source, target, restored))
    except OSError as exc:
        rollback_errors: list[str] = []
        for kind, source, target, names in reversed(completed):
            if kind == "directory":
                restored_dir, back_kind = safe_move_dir(source, target, log)
                if not restored_dir:
                    rollback_errors.append(f"{source}: {back_kind}")
            else:
                for name in reversed(names):
                    restored_file, back_kind = safe_move_file(
                        source.parent / name, target.parent / name, log
                    )
                    if not restored_file:
                        rollback_errors.append(f"{name}: {back_kind}")
        message = str(exc)
        if rollback_errors:
            message += f"; rollback failed: {'; '.join(rollback_errors)}"
        return MoveResult(errors=({"path": str(path), "error": message},))
    Path(path).unlink(missing_ok=True)
    return MoveResult(moved=tuple({"path": str(source), "target": str(target)} for _kind, source, target, _names in planned))
