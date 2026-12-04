from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from app.services.face_library_reconnect import (
    inspect_saved_face_libraries,
    preview_face_library_reconnect,
    reconnect_face_library,
)
from infra.cancel import Cancelled


def _saved_index(path: Path, old: Path, new: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE face_scan_images(image_path TEXT PRIMARY KEY, file_size INTEGER, mtime_ns INTEGER);
            CREATE TABLE face_index(image_path TEXT, face_index INTEGER, PRIMARY KEY(image_path,face_index));
            CREATE TABLE face_labels(image_path TEXT, face_index INTEGER, person_name TEXT);
            CREATE TABLE person_prototype_faces(image_path TEXT, face_index INTEGER);
            CREATE TABLE person_profiles(cover_image_path TEXT);
            CREATE TABLE person_prototypes(person_name TEXT);
        """)
        for name in ("same.png", "changed.png", "missing.png"):
            photo = old / name
            stat = (new / "same.png").stat()
            db.execute("INSERT INTO face_scan_images VALUES (?,?,?)", (str(photo), stat.st_size, stat.st_mtime_ns))
            db.execute("INSERT INTO face_index VALUES (?,0)", (str(photo),))
        db.execute("INSERT INTO face_labels VALUES (?,0,'Mary')", (str(old / "same.png"),))
        db.execute("INSERT INTO person_prototype_faces VALUES (?,0)", (str(old / "same.png"),))
        db.execute("INSERT INTO person_profiles VALUES (?)", (str(old / "same.png"),))
    return path


def test_reconnect_snapshots_paths_and_keeps_recoverable_original(tmp_path: Path) -> None:
    photos = tmp_path / "new-photos"
    photos.mkdir()
    (photos / "same.png").write_bytes(b"fixture")
    (photos / "changed.png").write_bytes(b"changed content")
    old = tmp_path / "old-photos"
    source = _saved_index(tmp_path / "archive/cache/face_search_human_scrfd_10g_kps__arcface_r100_glint360k.db", old, photos)
    original = source.read_bytes()
    library, = inspect_saved_face_libraries(source.parent.parent)
    preview = preview_face_library_reconnect(library, [(old, photos)])
    assert (library.people, library.faces, preview.reusable, preview.changed, preview.unavailable) == (1, 3, 1, 1, 1)

    dest = _saved_index(tmp_path / "current/cache" / source.name, old, photos)
    prior = dest.read_bytes()
    with pytest.raises(FileExistsError):
        reconnect_face_library(preview, dest)
    with pytest.raises(Cancelled):
        reconnect_face_library(preview, dest, replace_existing=True, cancel_check=lambda: True)
    assert dest.read_bytes() == prior

    backup = reconnect_face_library(preview, dest, replace_existing=True)
    assert backup is not None and backup.exists()
    assert inspect_saved_face_libraries(backup.parent.parent)[0].people == 1
    assert source.read_bytes() == original
    with closing(sqlite3.connect(dest)) as db:
        assert db.execute("SELECT image_path, person_name FROM face_labels").fetchone() == (str(photos / "same.png"), "Mary")
        assert db.execute("SELECT image_path FROM person_prototype_faces").fetchone() == (str(photos / "same.png"),)
        assert db.execute("SELECT cover_image_path FROM person_profiles").fetchone() == (str(photos / "same.png"),)
        assert db.execute("SELECT COUNT(*) FROM face_index WHERE image_path=?", (str(photos / "missing.png"),)).fetchone() == (1,)


    # The same flow repairs the active library again after a later move,
    # preserving any names added since the first reconnect.
    moved = tmp_path / "moved-again"
    photos.rename(moved)
    current, = inspect_saved_face_libraries(dest.parent.parent)
    moved_preview = preview_face_library_reconnect(current, [(photos, moved)])
    assert reconnect_face_library(moved_preview, dest, replace_existing=True) is not None
    with closing(sqlite3.connect(dest)) as db:
        assert db.execute("SELECT image_path FROM face_labels").fetchone() == (str(moved / "same.png"),)
