from pathlib import Path

import pytest
from PIL import Image

from app.services.discovery import ImageDiscoveryService
from app.services.library_catalog import CatalogQuery, LibraryCatalogService


def write_photo(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8)).save(path)


def test_shared_discovery_publishes_photos_and_preserves_catalog_ownership(tmp_path):
    parent = tmp_path / "photos"
    child = parent / "trip"
    outside_photo = parent / "album.jpg"
    inside_photo = child / "trip.jpg"
    write_photo(outside_photo)
    write_photo(inside_photo)
    catalog = LibraryCatalogService(db_path=tmp_path / "catalog.sqlite3")
    child_root = catalog.register_root(child)
    catalog.scan_root(child_root.root_id)
    batches = []
    discovery = ImageDiscoveryService().discover_roots_result(
        [str(parent)], recursive=True, on_photo_batch=batches.append,
    )
    assert batches and all(len(batch) <= 128 for batch in batches)
    assert sorted(photo for batch in batches for photo in batch) == sorted(discovery.paths)
    catalog.index_discovered_folder(str(parent), discovery.fingerprints, complete=True)
    assets = {Path(item.image_path): item.root_id for item in catalog.query_assets(CatalogQuery()).items}
    assert set(assets) == {inside_photo, outside_photo}
    assert assets[inside_photo] == child_root.root_id

    inside_photo.unlink()
    catalog.index_discovered_folder(str(child), (), complete=False)
    assert catalog.query_assets(CatalogQuery()).total_count == 2
    catalog.index_discovered_folder(str(child), (), complete=True)
    assert [item.image_path for item in catalog.query_assets(CatalogQuery()).items] == [str(outside_photo)]


def test_subfolder_indexing_and_removal_leave_siblings_outside_the_operation(tmp_path):
    parent = tmp_path / "photos"
    child = parent / "selected"
    inside_photo = child / "inside.jpg"
    outside_photo = parent / "outside.jpg"
    write_photo(outside_photo)
    write_photo(inside_photo)
    catalog = LibraryCatalogService(db_path=tmp_path / "catalog.sqlite3")
    root = catalog.register_root(parent)
    catalog.scan_root(root.root_id)
    inside_photo.unlink()
    outside_photo.unlink()
    catalog.index_discovered_folder(str(child), (), complete=True)
    assert [item.image_path for item in catalog.query_assets(CatalogQuery()).items] == [str(outside_photo)]

    write_photo(inside_photo)
    snapshot = ImageDiscoveryService().discover_roots_result([str(child)], recursive=True)
    catalog.index_discovered_folder(str(child), snapshot.fingerprints, complete=True, paused=(str(child),))
    assert catalog.query_assets(CatalogQuery()).total_count == 1
    catalog.index_discovered_folder(str(child), snapshot.fingerprints, complete=True)
    catalog.remove_folder_index(str(child))
    assert inside_photo.exists()
    assert [item.image_path for item in catalog.query_assets(CatalogQuery()).items] == [str(outside_photo)]


def test_disconnected_folder_does_not_reconcile_its_saved_index(tmp_path, monkeypatch):
    folder = tmp_path / "photos"
    photo = folder / "kept.jpg"
    write_photo(photo)
    catalog = LibraryCatalogService(db_path=tmp_path / "catalog.sqlite3")
    root = catalog.register_root(folder)
    catalog.scan_root(root.root_id)
    parked = tmp_path / "offline"

    def disconnect_at_reconciliation(path):
        assert path == str(folder)
        folder.rename(parked)
        return False

    monkeypatch.setattr("app.services.library_catalog.photo_root_is_available", disconnect_at_reconciliation)
    with pytest.raises(FileNotFoundError, match="folder is unavailable"):
        catalog.index_discovered_folder(str(folder), (), complete=True)

    assert [item.image_path for item in catalog.query_assets(CatalogQuery()).items] == [str(photo)]
    assert (parked / photo.name).is_file()
