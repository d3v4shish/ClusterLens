"""Inspect and reconnect a saved People database using a staged SQLite snapshot."""
from __future__ import annotations

import os
import re
import sqlite3
import stat as stat_mode
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from app.path_scope import PathScope, roots_scope_sql
from infra.cancel import raise_if_cancelled


# All operational path columns in the supported face schema. Audit entries
# retain the paths as they were recorded when the operation happened.
_PATH_COLUMNS = (
    ("face_index", "image_path"),
    ("face_scan_images", "image_path"),
    ("face_labels", "image_path"),
    ("pending_face_labels", "image_path"),
    ("rejected_face_labels", "image_path"),
    ("person_prototype_faces", "image_path"),
    ("person_profiles", "cover_image_path"),
)


@dataclass(frozen=True)
class SavedFaceLibrary:
    database: Path
    detector: str
    embedder: str
    people: int
    faces: int
    photos: int
    suggested_root: str


@dataclass(frozen=True)
class FaceLibraryReconnectPreview:
    library: SavedFaceLibrary
    mappings: tuple[tuple[Path, Path], ...]
    reusable: int
    changed: int
    unavailable: int


def _read_database(path: Path, *, immutable: bool = False) -> sqlite3.Connection:
    options = "&immutable=1" if immutable else ""
    return sqlite3.connect(f"{path.absolute().as_uri()}?mode=ro{options}", uri=True, timeout=2)


def scoped_face_count(database: Path, scope: PathScope) -> tuple[int, int]:
    """Return the visible and unnamed face counts for the active folders."""
    where, args = roots_scope_sql("i.image_path", scope)
    with closing(_read_database(database)) as db:
        total, unnamed = db.execute(
            f"""SELECT COUNT(*), COUNT(*) - COUNT(l.person_name)
            FROM face_index i LEFT JOIN face_labels l USING(image_path, face_index)
            WHERE i.hidden=0 AND {where}""", args,
        ).fetchone()
    return int(total), int(unnamed)


def _snapshot_state(path: Path):
    state = []
    for filename in (path, Path(str(path) + "-wal"), Path(str(path) + "-journal")):
        try:
            info = filename.stat()
        except FileNotFoundError:
            state.append(None)
        else:
            state.append((info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino))
    return tuple(state)


def _backup(source, target, cancel_check) -> None:
    def progress(status, _remaining, _total):
        raise_if_cancelled(cancel_check)
        if status not in (sqlite3.SQLITE_OK, sqlite3.SQLITE_DONE):
            raise ValueError("The saved database is busy or unreadable. Close its People jobs and retry.")

    source.backup(target, pages=128, progress=progress)


def _copy_saved_database(source: Path, target, cancel_check) -> None:
    before = _snapshot_state(source)
    # A closed archive with no uncommitted sidecar can be read from a
    # read-only volume, which may reject the WAL locking used by backup.
    immutable = all(sidecar is None or sidecar[0] == 0 for sidecar in before[1:])
    with closing(_read_database(source, immutable=immutable)) as old:
        _backup(old, target, cancel_check)
    if immutable and _snapshot_state(source) != before:
        raise ValueError("The saved database changed during reconnect. Close that library and preview it again.")


def inspect_saved_face_libraries(data_home: Path) -> tuple[SavedFaceLibrary, ...]:
    """List supported, populated human face stores in the chosen Data Home."""
    libraries = []
    for path in sorted((data_home / "cache").glob("face_search*.db")):
        if path.name == "face_search_index.db":
            detector, embedder = "mtcnn_builtin", "vggface2_builtin"
        else:
            match = re.fullmatch(r"face_search_human_([a-z0-9_.-]+)__([a-z0-9_.-]+)\.db", path.name)
            if not match or path.stem.endswith("_session"):
                continue
            detector, embedder = match.groups()
        try:
            with closing(_read_database(path)) as db:
                photos = [Path(row[0]) for row in db.execute("SELECT image_path FROM face_scan_images")]
                faces = db.execute("SELECT COUNT(*) FROM face_index").fetchone()[0]
                people = db.execute("SELECT COUNT(DISTINCT person_name) FROM face_labels").fetchone()[0]
        except sqlite3.DatabaseError:
            continue
        if photos or faces:
            common = os.path.commonpath([str(photo.parent) for photo in photos]) if photos else ""
            libraries.append(SavedFaceLibrary(path, detector, embedder, people, faces, len(photos), common))
    return tuple(sorted(libraries, key=lambda library: (-library.people, -library.faces)))


def _photo_mapping(connection, mappings, cancel_check):
    """Validate the root map and resolve every operational image reference."""
    tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    columns = [(table, column) for table, column in _PATH_COLUMNS if table in tables]
    paths = {
        str(row[0]) for table, column in columns
        for row in connection.execute(f"SELECT DISTINCT {column} FROM {table} WHERE {column}<>''")
    }
    mapped = {}
    destinations = set()
    for original in sorted(paths):
        raise_if_cancelled(cancel_check)
        path = Path(original)
        if not path.is_absolute() or ".." in path.parts:
            raise ValueError("The saved library contains an invalid photo reference.")
        matches = [(old, new) for old, new in mappings if path.is_relative_to(old)]
        if matches:
            old, new = max(matches, key=lambda pair: len(pair[0].parts))
            destination = str(new / path.relative_to(old))
        else:
            destination = original
        key = Path(destination).resolve()
        if key in destinations:
            raise ValueError("Two saved photo paths would refer to the same file. Change the folder mappings.")
        destinations.add(key)
        mapped[original] = destination
    return columns, mapped


def _reconnect_counts(db, mapped, cancel_check):
    reusable = changed = unavailable = 0
    for path, size, mtime in db.execute("SELECT image_path, file_size, mtime_ns FROM face_scan_images"):
        raise_if_cancelled(cancel_check)
        try:
            stat = Path(mapped[path]).stat()
        except OSError:
            unavailable += 1
            continue
        if not stat_mode.S_ISREG(stat.st_mode):
            unavailable += 1
        elif (stat.st_size, stat.st_mtime_ns) == (size, mtime):
            reusable += 1
        else:
            changed += 1
    return reusable, changed, unavailable


def preview_face_library_reconnect(library, mappings, *, cancel_check=None) -> FaceLibraryReconnectPreview:
    """Summarize what can be reused after the caller's explicit relocations."""
    normalized = tuple((Path(old).absolute(), Path(new).resolve(strict=True)) for old, new in mappings)
    if len({old for old, _ in normalized}) != len(normalized) or any(not new.is_dir() for _, new in normalized):
        raise ValueError("Choose one readable destination for each old folder.")
    with closing(_read_database(library.database)) as db:
        db.execute("BEGIN")
        _, mapped = _photo_mapping(db, normalized, cancel_check)
        counts = _reconnect_counts(db, mapped, cancel_check)
    return FaceLibraryReconnectPreview(library, normalized, *counts)


def reconnect_face_library(preview, destination: Path, *, replace_existing=False, cancel_check=None) -> Path | None:
    """Publish a verified remapped snapshot. Return the previous store's recovery copy."""
    source = preview.library.database
    destination = Path(destination)
    backup = None
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".face-reconnect-", dir=destination.parent) as folder:
        staged = Path(folder) / "library.db"
        with closing(sqlite3.connect(staged)) as new:
            _copy_saved_database(source, new, cancel_check)
            columns, mapped = _photo_mapping(new, preview.mappings, cancel_check)
            counts = _reconnect_counts(new, mapped, cancel_check)
            people = new.execute("SELECT COUNT(DISTINCT person_name) FROM face_labels").fetchone()[0]
            faces = new.execute("SELECT COUNT(*) FROM face_index").fetchone()[0]
            if counts != (preview.reusable, preview.changed, preview.unavailable) or (
                people, faces
            ) != (preview.library.people, preview.library.faces):
                raise ValueError("The saved library or photo files changed. Preview the reconnect again.")
            # Move changed keys into a temporary namespace first so chained
            # mappings cannot overwrite another row's original reference.
            prefix = "clusterlens-reconnect-" + uuid4().hex + ":"
            changes = [(old, target) for old, target in mapped.items() if old != target]
            with new:
                for table, column in columns:
                    raise_if_cancelled(cancel_check)
                    sql = f"UPDATE {table} SET {column}=? WHERE {column}=?"
                    new.executemany(sql, [(prefix + old, old) for old, _ in changes])
                    new.executemany(sql, [(target, prefix + old) for old, target in changes])
            if new.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise ValueError("The remapped face library did not pass its integrity check.")
            new.execute("PRAGMA journal_mode=DELETE")
        if destination.exists():
            with closing(sqlite3.connect(destination, timeout=2)) as current:
                has_data = any(
                    current.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()
                    for table in ("face_scan_images", "face_index", "face_labels", "person_profiles", "person_prototypes")
                )
                if has_data and not replace_existing:
                    raise FileExistsError("The destination contains a saved People library. Choose Keep current or Replace with backup.")
                if current.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                    raise ValueError("The current People library is in use. Try again when its jobs finish.")
                if has_data:
                    recovery = destination.parent / ".face_reconnect_backups" / uuid4().hex / "cache"
                    recovery.mkdir(parents=True)
                    backup = recovery / destination.name
                    staged_backup = Path(folder) / "previous.db"
                    with closing(sqlite3.connect(staged_backup)) as saved:
                        _backup(current, saved, cancel_check)
                    os.replace(staged_backup, backup)
        raise_if_cancelled(cancel_check)
        if any(Path(str(destination) + suffix).exists() for suffix in ("-wal", "-shm")):
            raise ValueError("The current People library still has an open SQLite connection. Try again shortly.")
        for suffix in (".faiss", ".faiss.json"):
            Path(str(destination) + suffix).unlink(missing_ok=True)
        os.replace(staged, destination)
    return backup
